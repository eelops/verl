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

"""Resumable Google Drive API v3 uploader for VisTool-RL 2.0 checkpoints.

Uses the narrow ``https://www.googleapis.com/auth/drive.file`` scope so it only
manages folders/files created by this app inside ``MyDrive/vistool_rl_v2/``.

Modes:
  1. Authorize once locally (opens browser OAuth consent & saves refreshable token):
     ``python upload_to_gdrive.py --auth --client-id <ID> --client-secret-file <FILE> --token-path ~/.config/vistool_gdrive/token.json``
  2. Upload a file or directory recursively with resumable 32 MiB chunks:
     ``python upload_to_gdrive.py --token-path /content/.gdrive_token.json --upload /content/vistool_v2_outputs/g1_sft_v2 --drive-path vistool_rl_v2/checkpoints/g1_sft_v2``
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any

DRIVE_SCOPES = ["https://www.googleapis.com/auth/drive.file"]
DEFAULT_TOKEN_PATH = Path.home() / ".config" / "vistool_gdrive" / "token.json"
CHUNK_SIZE_BYTES = 32 * 1024 * 1024  # 32 MiB resumable chunks


def run_local_auth(client_id: str, client_secret_file: Path, token_path: Path) -> None:
    from google_auth_oauthlib.flow import InstalledAppFlow

    client_secret = client_secret_file.read_text(encoding="utf-8").strip()
    assert client_secret, "Client secret file is empty."

    client_config = {
        "installed": {
            "client_id": client_id.strip(),
            "client_secret": client_secret,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": ["http://localhost"],
        }
    }
    flow = InstalledAppFlow.from_client_config(client_config, DRIVE_SCOPES)
    creds = flow.run_local_server(port=0, access_type="offline", prompt="consent")

    token_path.parent.mkdir(parents=True, exist_ok=True)
    token_path.write_text(creds.to_json(), encoding="utf-8")
    try:
        os.chmod(token_path, 0o600)
    except OSError:
        pass
    print(f"[Drive Auth] Saved refreshable OAuth token to {token_path} (scope=drive.file)")


def _build_drive_service(token_path: Path) -> Any:
    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build

    creds = Credentials.from_authorized_user_file(str(token_path), DRIVE_SCOPES)
    if creds.expired and creds.refresh_token:
        creds.refresh(Request())
        token_path.write_text(creds.to_json(), encoding="utf-8")
    return build("drive", "v3", credentials=creds, cache_discovery=False)


def _escape_q(val: str) -> str:
    return val.replace("\\", "\\\\").replace("'", "\\'")


def _ensure_folder(service: Any, folder_parts: list[str]) -> str:
    parent_id = "root"
    for part in folder_parts:
        if not part:
            continue
        q = (
            f"name = '{_escape_q(part)}' and "
            f"'{parent_id}' in parents and "
            "mimeType = 'application/vnd.google-apps.folder' and trashed = false"
        )
        res = service.files().list(q=q, spaces="drive", fields="files(id, name)", pageSize=5).execute()
        files = res.get("files", [])
        if files:
            parent_id = files[0]["id"]
        else:
            meta = {
                "name": part,
                "mimeType": "application/vnd.google-apps.folder",
                "parents": [parent_id],
            }
            created = service.files().create(body=meta, fields="id").execute()
            parent_id = created["id"]
    return parent_id


def _upload_single_file(service: Any, local_file: Path, parent_id: str) -> str:
    from googleapiclient.http import MediaFileUpload

    fname = local_file.name
    size_mb = local_file.stat().st_size / (1024**2)

    q = f"name = '{_escape_q(fname)}' and '{parent_id}' in parents and trashed = false"
    existing = service.files().list(q=q, spaces="drive", fields="files(id)", pageSize=5).execute().get("files", [])

    media = MediaFileUpload(str(local_file), resumable=True, chunksize=CHUNK_SIZE_BYTES)
    if existing:
        file_id = existing[0]["id"]
        req = service.files().update(fileId=file_id, media_body=media, fields="id")
    else:
        meta = {"name": fname, "parents": [parent_id]}
        req = service.files().create(body=meta, media_body=media, fields="id")

    resp = None
    while resp is None:
        status, resp = req.next_chunk()
        if status and size_mb >= 50:
            print(f"  [Drive] {fname}: {status.progress() * 100:.0f}% ({size_mb:.1f} MiB)", flush=True)
    print(f"[Drive] Uploaded {fname} ({size_mb:.2f} MiB) -> id={resp['id']}", flush=True)
    return str(resp["id"])


def upload_path(service: Any, local_path: Path, drive_rel_path: str) -> int:
    parts = [p for p in drive_rel_path.replace("\\", "/").split("/") if p]
    if local_path.is_file():
        folder_id = _ensure_folder(service, parts[:-1] if len(parts) > 1 else [])
        _upload_single_file(service, local_path, folder_id)
        return 1

    assert local_path.is_dir(), f"Path not found: {local_path}"
    base_folder_id = _ensure_folder(service, parts)
    count = 0
    for root, _, files in os.walk(local_path):
        rel = Path(root).relative_to(local_path)
        sub_parts = [p for p in rel.parts if p and p != "."]
        target_folder_id = base_folder_id
        if sub_parts:
            target_folder_id = _ensure_folder(service, parts + sub_parts)
        for fname in sorted(files):
            if fname == "_UPLOAD_COMPLETE.json":
                continue
            _upload_single_file(service, Path(root) / fname, target_folder_id)
            count += 1
    # Upload completion marker LAST so partial/interrupted transfers are never treated as complete.
    import json as _json
    import tempfile as _tempfile
    import time as _time

    with _tempfile.TemporaryDirectory() as td:
        marker = Path(td) / "_UPLOAD_COMPLETE.json"
        marker.write_text(
            _json.dumps({"files_uploaded": count, "completed_at_utc": _time.strftime("%Y-%m-%dT%H:%M:%SZ", _time.gmtime())}),
            encoding="utf-8",
        )
        _upload_single_file(service, marker, base_folder_id)
    return count


def _find_path_entry(service: Any, drive_rel_path: str) -> dict[str, Any] | None:
    parts = [p for p in drive_rel_path.replace("\\", "/").split("/") if p]
    parent_id = "root"
    entry: dict[str, Any] | None = None
    for part in parts:
        q = f"name = '{_escape_q(part)}' and '{parent_id}' in parents and trashed = false"
        res = service.files().list(q=q, spaces="drive", fields="files(id, name, mimeType)", pageSize=5).execute()
        files = res.get("files", [])
        if not files:
            return None
        entry = files[0]
        parent_id = entry["id"]
    return entry


def _download_file(service: Any, file_id: str, local_file: Path) -> None:
    from googleapiclient.http import MediaIoBaseDownload

    local_file.parent.mkdir(parents=True, exist_ok=True)
    req = service.files().get_media(fileId=file_id)
    with local_file.open("wb") as fh:
        downloader = MediaIoBaseDownload(fh, req, chunksize=CHUNK_SIZE_BYTES)
        done = False
        while not done:
            _, done = downloader.next_chunk()
    size_mb = local_file.stat().st_size / (1024**2)
    print(f"[Drive] Downloaded {local_file.name} ({size_mb:.2f} MiB) -> {local_file}", flush=True)


def download_path(service: Any, drive_rel_path: str, local_dest: Path) -> int:
    entry = _find_path_entry(service, drive_rel_path)
    if entry is None:
        raise FileNotFoundError(f"Drive path not found: MyDrive/{drive_rel_path}")
    folder_mime = "application/vnd.google-apps.folder"
    if entry["mimeType"] != folder_mime:
        _download_file(service, entry["id"], local_dest)
        return 1

    count = 0

    def _walk(folder_id: str, dst_dir: Path) -> None:
        nonlocal count
        dst_dir.mkdir(parents=True, exist_ok=True)
        page_token = None
        while True:
            res = (
                service.files()
                .list(
                    q=f"'{folder_id}' in parents and trashed = false",
                    spaces="drive",
                    fields="nextPageToken, files(id, name, mimeType)",
                    pageSize=100,
                    pageToken=page_token,
                )
                .execute()
            )
            for item in res.get("files", []):
                if item["mimeType"] == folder_mime:
                    _walk(item["id"], dst_dir / item["name"])
                else:
                    _download_file(service, item["id"], dst_dir / item["name"])
                    count += 1
            page_token = res.get("nextPageToken")
            if not page_token:
                break

    _walk(entry["id"], local_dest)
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Authorize and sync VisTool-RL checkpoints with Google Drive.")
    parser.add_argument("--auth", action="store_true", help="Run one-time interactive OAuth2 browser consent.")
    parser.add_argument("--client-id", default="")
    parser.add_argument("--client-secret-file", default="")
    parser.add_argument("--token-path", default=str(DEFAULT_TOKEN_PATH))
    parser.add_argument("--upload", default="", help="Local file or directory to upload.")
    parser.add_argument("--drive-path", default="vistool_rl_v2", help="Destination path inside Google Drive MyDrive.")
    parser.add_argument("--download", default="", help="Drive relative path inside MyDrive to download.")
    parser.add_argument("--local-dest", default="", help="Local destination path for --download.")
    parser.add_argument("--verify", action="store_true", help="Verify token works by ensuring vistool_rl_v2 folder.")
    args = parser.parse_args()

    token_path = Path(os.path.expanduser(args.token_path))
    if args.auth:
        assert args.client_id and args.client_secret_file, "--auth requires --client-id and --client-secret-file."
        run_local_auth(args.client_id, Path(args.client_secret_file), token_path)

    if args.verify or args.upload or args.download:
        service = _build_drive_service(token_path)
        if args.verify:
            fid = _ensure_folder(service, ["vistool_rl_v2"])
            print(f"[Drive Verify] OK! Folder 'MyDrive/vistool_rl_v2' id={fid}", flush=True)
        if args.upload:
            n = upload_path(service, Path(args.upload), args.drive_path)
            print(f"[Drive Upload] Done: {n} file(s) synced to MyDrive/{args.drive_path}", flush=True)
        if args.download:
            assert args.local_dest, "--download requires --local-dest."
            n = download_path(service, args.download, Path(args.local_dest))
            print(f"[Drive Download] Done: {n} file(s) restored to {args.local_dest}", flush=True)


if __name__ == "__main__":
    main()
