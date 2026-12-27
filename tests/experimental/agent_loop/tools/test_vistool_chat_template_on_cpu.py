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

"""CPU tests for the VisTool chat template wiring (rendering + Hydra override parsing)."""

import unittest
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from jinja2 import Environment

REPO_ROOT = Path(__file__).resolve().parents[4]


def _hydra_quote(value: str) -> str:
    """Format a multi-line string as a Hydra-safe single-quoted override value."""
    return "'" + value.replace("'", "\\'") + "'"


class TestVisToolChatTemplateOnCPU(unittest.TestCase):
    """Verify the copied Qwen2.5-VL tool template renders tool schemas and survives Hydra parsing."""

    def test_chat_template_rendering_and_hydra_override_roundtrip(self):
        template_path = REPO_ROOT / "examples/vistool_trainer/configs/qwen_vl_tool_chat_template.jinja2"
        upstream_test_template_path = REPO_ROOT / "tests/experimental/agent_loop/qwen_vl_tool_chat_template.jinja2"
        template = template_path.read_text(encoding="utf-8")
        self.assertEqual(template, upstream_test_template_path.read_text(encoding="utf-8"))

        tools = [
            {
                "type": "function",
                "function": {
                    "name": "focus_chart_region",
                    "description": "Highlight a chart region.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "axis": {"type": "string"},
                            "targets": {"type": "array"},
                        },
                        "required": ["axis", "targets"],
                    },
                },
            }
        ]
        messages = [
            {"role": "system", "content": "You are a chart analyst."},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": "chart.png"},
                    {"type": "text", "text": "Which team won?"},
                ],
            },
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "type": "function",
                        "function": {
                            "name": "focus_chart_region",
                            "arguments": {"axis": "y", "targets": ["Ferrari"]},
                        },
                    }
                ],
            },
            {"role": "tool", "content": "Focused on ['Ferrari']."},
        ]
        rendered = (
            Environment().from_string(template).render(messages=messages, tools=tools, add_generation_prompt=True)
        )
        self.assertIn("<tools>", rendered)
        self.assertIn("focus_chart_region", rendered)
        self.assertIn("<tool_call>", rendered)
        self.assertIn("</tool_response>", rendered)
        self.assertTrue(rendered.endswith("<|im_start|>assistant\n"))

        override = f"actor_rollout_ref.model.custom_chat_template={_hydra_quote(template)}"
        if GlobalHydra.instance().is_initialized():
            GlobalHydra.instance().clear()
        with initialize_config_dir(config_dir=str(REPO_ROOT / "verl/trainer/config"), version_base=None):
            cfg = compose(config_name="ppo_trainer", overrides=[override])
        self.assertEqual(cfg.actor_rollout_ref.model.custom_chat_template, template)

        script = (REPO_ROOT / "examples/vistool_trainer/run_qwen2_5_vl_3b_fsdp.sh").read_text(encoding="utf-8")
        self.assertIn("custom_chat_template", script)
        self.assertNotIn("$(cat", script)


if __name__ == "__main__":
    unittest.main()
