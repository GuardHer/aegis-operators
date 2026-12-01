#!/usr/bin/env python3
"""Upload a packed operator archive (.zip or .aegisop.tar.gz) to an AegisVision API server."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import sys
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def _login(api_base: str, username: str, password: str) -> str:
    url = f"{api_base.rstrip('/')}/api/v1/auth/login"
    payload = json.dumps({"username": username, "password": password}).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    # Support both {"data": {"access_token": ...}} and {"access_token": ...}
    data = body.get("data", body)
    token = data.get("access_token") or data.get("token")
    if not token:
        raise RuntimeError(f"login response missing access_token: {body}")
    return str(token)


def _build_multipart(field_name: str, file_path: Path) -> tuple[bytes, str]:
    boundary = f"----AegisOpUpload{uuid.uuid4().hex}"
    content_type = mimetypes.guess_type(file_path.name)[0] or "application/octet-stream"
    file_bytes = file_path.read_bytes()
    parts = [
        f"--{boundary}\r\n".encode("utf-8"),
        (
            f'Content-Disposition: form-data; name="{field_name}"; '
            f'filename="{file_path.name}"\r\n'
        ).encode("utf-8"),
        f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"),
        file_bytes,
        f"\r\n--{boundary}--\r\n".encode("utf-8"),
    ]
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Upload an operator package to AegisVision.")
    parser.add_argument("archive", type=Path, help="Path to .zip or .aegisop.tar.gz package")
    parser.add_argument(
        "--api",
        default=os.environ.get("AEGIS_API_URL", "http://127.0.0.1:8080"),
        help="AegisVision API base URL (default: $AEGIS_API_URL or http://127.0.0.1:8080)",
    )
    parser.add_argument("--token", default=os.environ.get("AEGIS_TOKEN", ""), help="Bearer access token")
    parser.add_argument("--username", default=os.environ.get("AEGIS_USERNAME", "admin"), help="Login username")
    parser.add_argument("--password", default=os.environ.get("AEGIS_PASSWORD", ""), help="Login password")
    args = parser.parse_args(argv)

    if not args.archive.is_file():
        print(f"ERROR: archive not found: {args.archive}", file=sys.stderr)
        return 1

    try:
        token = args.token
        if not token:
            if not args.password:
                print("ERROR: provide --token or --password (or AEGIS_TOKEN / AEGIS_PASSWORD)", file=sys.stderr)
                return 1
            token = _login(args.api, args.username, args.password)

        body, content_type = _build_multipart("file", args.archive)
        url = f"{args.api.rstrip('/')}/api/v1/operators/upload"
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": content_type,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            resp_text = resp.read().decode("utf-8")
            print(f"UPLOADED ({resp.status}): {resp_text}")
            return 0
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        print(f"HTTP ERROR {exc.code}: {err_body}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
