#!/usr/bin/env python3
"""Upload one or more packed operator archives (.zip / .aegisop.tar.gz) or a bundle to AegisVision."""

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
    data = body.get("data", body)
    token = data.get("access_token") or data.get("token")
    if not token:
        raise RuntimeError(f"login response missing access_token: {body}")
    return str(token)


def _build_multipart_batch(file_paths: list[Path], overwrite_unused: bool) -> tuple[bytes, str]:
    boundary = f"----AegisOpBatchUpload{uuid.uuid4().hex}"
    parts: list[bytes] = []

    if overwrite_unused:
        parts.extend(
            [
                f"--{boundary}\r\n".encode("utf-8"),
                b'Content-Disposition: form-data; name="overwrite_unused"\r\n\r\n',
                b"true\r\n",
            ]
        )

    for fp in file_paths:
        content_type = mimetypes.guess_type(fp.name)[0] or "application/octet-stream"
        parts.extend(
            [
                f"--{boundary}\r\n".encode("utf-8"),
                (
                    f'Content-Disposition: form-data; name="files"; '
                    f'filename="{fp.name}"\r\n'
                ).encode("utf-8"),
                f"Content-Type: {content_type}\r\n\r\n".encode("utf-8"),
                fp.read_bytes(),
                b"\r\n",
            ]
        )

    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


def _resolve_inputs(raw_paths: list[Path]) -> list[Path]:
    files: list[Path] = []
    for p in raw_paths:
        if p.is_dir():
            for child in sorted(p.iterdir()):
                if child.is_file() and child.name.endswith((".zip", ".tar.gz", ".tgz")):
                    files.append(child)
        elif p.is_file():
            files.append(p)
        else:
            raise FileNotFoundError(f"archive not found: {p}")
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Upload one or more operator packages or a bundle to AegisVision."
    )
    parser.add_argument(
        "archives",
        nargs="+",
        type=Path,
        help="One or more .zip / .aegisop.tar.gz packages, a bundle .zip, or a directory",
    )
    parser.add_argument(
        "--api",
        default=os.environ.get("AEGIS_API_URL", "http://127.0.0.1:8080"),
        help="AegisVision API base URL (default: $AEGIS_API_URL or http://127.0.0.1:8080)",
    )
    parser.add_argument("--token", default=os.environ.get("AEGIS_TOKEN", ""), help="Bearer access token")
    parser.add_argument("--username", default=os.environ.get("AEGIS_USERNAME", "admin"), help="Login username")
    parser.add_argument("--password", default=os.environ.get("AEGIS_PASSWORD", ""), help="Login password")
    parser.add_argument(
        "--overwrite-unused",
        action="store_true",
        help="Allow overwriting an existing same-version package if it is unused",
    )
    args = parser.parse_args(argv)

    try:
        file_paths = _resolve_inputs(args.archives)
        if not file_paths:
            print("ERROR: no operator archive files found", file=sys.stderr)
            return 1

        token = args.token
        if not token:
            if not args.password:
                print("ERROR: provide --token or --password (or AEGIS_TOKEN / AEGIS_PASSWORD)", file=sys.stderr)
                return 1
            token = _login(args.api, args.username, args.password)

        body, content_type = _build_multipart_batch(file_paths, args.overwrite_unused)
        url = f"{args.api.rstrip('/')}/api/v1/operators/upload/batch"
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": content_type,
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        data = payload.get("data", payload)
        print(
            f"Batch upload finished: total={data.get('total', 0)}, "
            f"imported={data.get('imported_count', 0)}, "
            f"skipped={data.get('skipped_count', 0)}, "
            f"failed={data.get('failed_count', 0)}"
        )
        for item in data.get("items", []):
            action = item.get("action", "")
            key = item.get("package_key") or item.get("source_filename")
            reason = f" ({item['reason']})" if item.get("reason") else ""
            print(f"  [{action:12s}] {key}{reason}")
        return 1 if data.get("failed_count", 0) > 0 else 0
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        print(f"HTTP ERROR {exc.code}: {err_body}", file=sys.stderr)
        return 1
    except Exception as exc:  # noqa: BLE001
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
