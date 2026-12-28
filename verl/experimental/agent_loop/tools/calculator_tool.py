# Copyright 2026 Bytedance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Safe AST-evaluated arithmetic calculator tool for VisTool-RL 2.0.

Implemented as a ``BaseTool`` subclass (rather than a stateless ``@function_tool``)
so ``ToolAgentLoop`` passes ``agent_data`` into ``execute()`` and records
``vistool_valid_calls``, ``vistool_total_calls``, and ``vistool_history`` for
``MR.DAPO`` credit assignment and invalid-call penalties.
"""

from __future__ import annotations

import ast
import json
import math
import operator
from typing import Any, Optional
from uuid import uuid4

from verl.experimental.agent_loop.tools.base_tool import BaseTool
from verl.experimental.agent_loop.tools.chart_vision_tool import _record_agent_tool_state
from verl.experimental.agent_loop.tools.schemas import (
    OpenAIFunctionParametersSchema,
    OpenAIFunctionPropertySchema,
    OpenAIFunctionSchema,
    OpenAIFunctionToolSchema,
    ToolResponse,
)

MAX_EXPONENT_ABS = 1000.0
MAX_RESULT_ABS = 1e100
MAX_AST_NODES = 128

_BINARY_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


def _safe_sum(*args: Any) -> float:
    if len(args) == 1 and isinstance(args[0], (list, tuple)):
        return float(sum(float(x) for x in args[0]))
    return float(sum(float(x) for x in args))


def _safe_mean(*args: Any) -> float:
    values = list(args[0]) if len(args) == 1 and isinstance(args[0], (list, tuple)) else list(args)
    if not values:
        raise ValueError("mean() requires at least one number.")
    return float(sum(float(x) for x in values) / len(values))


def _safe_round(value: float, ndigits: Optional[float] = None) -> float:
    if ndigits is None:
        return float(round(float(value)))
    nd = int(ndigits)
    if abs(nd) > 15:
        raise ValueError("round() ndigits out of safe range [-15, 15].")
    return float(round(float(value), nd))


def _safe_pow(base: float, exp: float) -> float:
    b = float(base)
    e = float(exp)
    if abs(e) > MAX_EXPONENT_ABS:
        raise ValueError(f"Exponent {e} exceeds safe bound {MAX_EXPONENT_ABS}.")
    if b < 0 and not e.is_integer():
        raise ValueError("Negative base raised to non-integer exponent is not supported.")
    res = b**e
    if isinstance(res, complex) or not math.isfinite(res) or abs(res) > MAX_RESULT_ABS:
        raise ValueError("Power result overflowed or is non-finite.")
    return float(res)


_SAFE_FUNCS: dict[str, Any] = {
    "abs": lambda x: float(abs(float(x))),
    "round": _safe_round,
    "min": lambda *xs: float(min(xs[0] if len(xs) == 1 and isinstance(xs[0], (list, tuple)) else xs)),
    "max": lambda *xs: float(max(xs[0] if len(xs) == 1 and isinstance(xs[0], (list, tuple)) else xs)),
    "sum": _safe_sum,
    "mean": _safe_mean,
    "avg": _safe_mean,
    "sqrt": lambda x: float(math.sqrt(float(x))),
    "pow": _safe_pow,
    "log": lambda x, base=math.e: float(math.log(float(x), float(base))),
    "log10": lambda x: float(math.log10(float(x))),
    "floor": lambda x: float(math.floor(float(x))),
    "ceil": lambda x: float(math.ceil(float(x))),
}


def _eval_ast_node(node: ast.AST) -> Any:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported literal type: {type(node.value).__name__}.")
        val = float(node.value)
        if not math.isfinite(val):
            raise ValueError("Non-finite numeric literal.")
        return val

    if isinstance(node, ast.Name):
        key = node.id.lower()
        if key in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[key]
        raise ValueError(f"Unknown identifier {node.id!r}.")

    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_ast_node(el) for el in node.elts]

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}.")
        val = _eval_ast_node(node.operand)
        if not isinstance(val, (int, float)):
            raise ValueError("Unary operator requires numeric operand.")
        return float(op_fn(val))

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        op_fn = _BINARY_OPS.get(op_type)
        if op_fn is None:
            raise ValueError(f"Unsupported binary operator: {op_type.__name__}.")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
            raise ValueError("Binary operator requires numeric operands.")
        if op_type is ast.Pow:
            return _safe_pow(left, right)
        if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
            raise ZeroDivisionError("Division by zero.")
        result = float(op_fn(left, right))
        if not math.isfinite(result) or abs(result) > MAX_RESULT_ABS:
            raise ValueError("Arithmetic result overflowed or is non-finite.")
        return result

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only direct calls to whitelisted math functions are allowed.")
        if node.keywords:
            raise ValueError("Keyword arguments are not supported in calculator expressions.")
        fn_name = node.func.id.lower()
        fn = _SAFE_FUNCS.get(fn_name)
        if fn is None:
            raise ValueError(f"Function {node.func.id!r} is not allowed.")
        eval_args = [_eval_ast_node(arg) for arg in node.args]
        result = float(fn(*eval_args))
        if not math.isfinite(result) or abs(result) > MAX_RESULT_ABS:
            raise ValueError("Function result overflowed or is non-finite.")
        return result

    raise ValueError(f"Disallowed expression construct: {type(node).__name__}.")


def _format_number(value: float) -> str:
    """Format a float cleanly without spurious binary floating-point artifacts."""
    if abs(value) < 1e-12:
        value = 0.0
    if abs(value - round(value)) <= 1e-9 and abs(value) < 1e15:
        return str(int(round(value)))
    return f"{value:.6f}".rstrip("0").rstrip(".")


def evaluate_math_expression(
    expression: Any,
    *,
    max_expr_len: int = 256,
) -> tuple[Optional[float], bool, str]:
    """Safely evaluate an arithmetic expression string using an AST whitelist.

    Args:
        expression: Arithmetic expression string (e.g. ``"(358.2 - 271.6) / 271.6 * 100"``).
        max_expr_len: Maximum allowed expression character length.

    Returns:
        Tuple ``(numeric_result, valid, formatted_message)``.
    """
    if not isinstance(expression, str):
        return None, False, f"Calculator error: expression must be a string, got {type(expression).__name__}."
    expr = expression.strip()
    if not expr:
        return None, False, "Calculator error: expression is empty."
    if len(expr) > max_expr_len:
        return None, False, f"Calculator error: expression exceeds max length {max_expr_len}."

    # Normalize common unicode math symbols produced by VLMs.
    normalized = (
        expr.replace("×", "*")
        .replace("÷", "/")
        .replace("−", "-")
        .replace("–", "-")
        .replace("^", "**")
    )

    try:
        tree = ast.parse(normalized, mode="eval")
    except SyntaxError as exc:
        return None, False, f"Calculator syntax error: {exc.msg}."

    node_count = sum(1 for _ in ast.walk(tree))
    if node_count > MAX_AST_NODES:
        return None, False, f"Calculator error: expression too complex ({node_count} AST nodes)."

    try:
        raw_val = _eval_ast_node(tree)
    except (ValueError, TypeError, ZeroDivisionError, OverflowError) as exc:
        return None, False, f"Calculator evaluation error: {exc}"

    if not isinstance(raw_val, (int, float)) or not math.isfinite(float(raw_val)):
        return None, False, "Calculator error: expression did not evaluate to a finite number."

    val = float(raw_val)
    formatted = _format_number(val)
    payload = json.dumps({"expression": expr, "result": formatted, "exact": val}, ensure_ascii=False)
    return val, True, payload


class CalculatorTool(BaseTool):
    """Stateful-tracked ``BaseTool`` for reliable arithmetic evaluation in VisTool-RL 2.0."""

    def __init__(self, config: dict, tool_schema: Optional[OpenAIFunctionToolSchema] = None):
        if tool_schema is None:
            tool_schema = self._default_schema()
        super().__init__(config, tool_schema)
        self.max_expr_len: int = int(config.get("max_expr_len", 256))
        self.valid_tool_reward: float = float(config.get("valid_tool_reward", 0.0))
        self._instance_dict: dict[str, dict[str, Any]] = {}

    @staticmethod
    def _default_schema() -> OpenAIFunctionToolSchema:
        return OpenAIFunctionToolSchema(
            type="function",
            function=OpenAIFunctionSchema(
                name="calculator",
                description=(
                    "Evaluate an arithmetic expression accurately. Supports +, -, *, /, **, parentheses, "
                    "and math functions abs, round, min, max, sum, mean, sqrt, pow, log, log10, floor, ceil."
                ),
                parameters=OpenAIFunctionParametersSchema(
                    type="object",
                    properties={
                        "expression": OpenAIFunctionPropertySchema(
                            type="string",
                            description="Arithmetic expression to evaluate, e.g. '(358.2 - 271.6) / 271.6 * 100'.",
                        ),
                    },
                    required=["expression"],
                ),
            ),
        )

    async def create(
        self, instance_id: Optional[str] = None, create_kwargs: Optional[dict[str, Any]] = None, **kwargs
    ) -> tuple[str, ToolResponse]:
        inst_id = instance_id or str(uuid4())
        self._instance_dict[inst_id] = dict(create_kwargs or {})
        return inst_id, ToolResponse()

    async def execute(self, instance_id: str, parameters: dict[str, Any], **kwargs) -> tuple[ToolResponse, float, dict]:
        agent_data = kwargs.get("agent_data")
        if not isinstance(parameters, dict):
            _record_agent_tool_state(
                agent_data,
                tool_name=self.name,
                valid=False,
                perturbation="none",
            )
            return (
                ToolResponse(
                    text=f"Calculator error: arguments must be a JSON object with key 'expression', got {type(parameters).__name__}."
                ),
                0.0,
                {"tool_valid": False, "tool_name": self.name},
            )
        expression = parameters.get("expression")
        value, valid, message = evaluate_math_expression(expression, max_expr_len=self.max_expr_len)

        _record_agent_tool_state(
            agent_data,
            tool_name=self.name,
            valid=valid,
            perturbation="none",
        )

        if not valid:
            return (
                ToolResponse(text=message),
                0.0,
                {"tool_valid": False, "tool_name": self.name},
            )

        return (
            ToolResponse(text=message),
            self.valid_tool_reward,
            {"tool_valid": True, "tool_name": self.name, "result": value},
        )

    async def release(self, instance_id: str, **kwargs) -> None:
        self._instance_dict.pop(instance_id, None)
