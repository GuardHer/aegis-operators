#!/usr/bin/env python3
"""Validate and pack one or all operators under operators/ (including base/task/logic) into dist/."""

from __future__ import annotations

import argparse
import hashlib
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from aegis_runtime.contract.manifest import pack_operator, validate_archive, validate_operator_dir
from aegis_runtime.contract.schema import generate_manifest_for_dir

REPO_ROOT = Path(__file__).resolve().parents[1]
OPERATORS_DIR = REPO_ROOT / "operators"
DEFAULT_DIST_DIR = REPO_ROOT / "dist"


def _all_operator_dirs() -> list[Path]:
    return sorted(
        p.parent
        for p in OPERATORS_DIR.rglob("operator.yaml")
        if p.is_file() and ".venv" not in p.parts
    )


def discover_operators(names: list[str] | None) -> list[Path]:
    all_dirs = _all_operator_dirs()
    if not names:
        return all_dirs

    by_key: dict[str, Path] = {}
    by_rel: dict[str, Path] = {}
    for d in all_dirs:
        rel = d.relative_to(OPERATORS_DIR).as_posix()
        by_rel[rel] = d
        by_rel[f"operators/{rel}"] = d
        by_key[d.name] = d

    dirs: list[Path] = []
    seen: set[Path] = set()
    for raw in names:
        token = raw.strip().strip("/").replace("\\", "/")
        if not token:
            continue
        matched = by_rel.get(token) or by_key.get(token)
        if matched is None:
            candidate = Path(token)
            if (candidate / "operator.yaml").is_file():
                matched = candidate.resolve()
        if matched is None:
            raise FileNotFoundError(
                f"operator not found: {raw!r} (available: {', '.join(sorted(by_key))})"
            )
        if matched not in seen:
            dirs.append(matched)
            seen.add(matched)
    return dirs


def create_bundle(packed_items: list[dict[str, Any]], out_path: Path) -> tuple[Path, str]:
    """Combine multiple packed operator archives into a single ZIP_STORED bundle with bundle.yaml."""
    bundle_meta = {
        "schema_version": "1.0",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "packages": [
            {
                "filename": item["path"].name,
                "operator_key": item["operator_key"],
                "name": item["name"],
                "version": item["version"],
                "role": item["role"],
                "arch": item["arch"],
                "accelerator": item["accelerator"],
                "sha256": item["sha256"],
                "size_bytes": item["size_bytes"],
            }
            for item in packed_items
        ],
    }
    bundle_yaml = yaml.safe_dump(bundle_meta, sort_keys=False, allow_unicode=True).encode("utf-8")

    # Use ZIP_STORED so inner .zip/.tar.gz archives are not re-compressed (sub-second bundling).
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("bundle.yaml", bundle_yaml)
        for item in packed_items:
            p: Path = item["path"]
            zf.write(p, arcname=p.name)

    h = hashlib.sha256()
    with out_path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return out_path, h.hexdigest()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and pack AegisVision operators.")
    parser.add_argument(
        "operators",
        nargs="*",
        help="Optional operator keys or relative paths under operators/ (e.g. helmet_cls or task/helmet_cls; default: all)",
    )
    parser.add_argument(
        "--format",
        choices=["zip", "tar.gz"],
        default="zip",
        help="Archive format: zip (default) or tar.gz (.aegisop.tar.gz)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_DIST_DIR,
        help="Output directory (default: dist/)",
    )
    parser.add_argument(
        "--gen-manifest",
        action="store_true",
        help="Regenerate operator.yaml from @operator_spec before validating and packing",
    )
    parser.add_argument(
        "--bundle",
        action="store_true",
        help="Also generate a combined multi-operator bundle .zip when packing >= 2 operators",
    )
    parser.add_argument(
        "--bundle-name",
        default="aegis-operators-bundle.zip",
        help="Filename for the combined bundle inside --out-dir (default: aegis-operators-bundle.zip)",
    )
    parser.add_argument(
        "--compile",
        choices=["source", "so"],
        default="source",
        help="Packaging mode: 'so' compiles business .py modules via Cython to native .so and strips source .py; 'source' packs raw .py (default: source)",
    )
    args = parser.parse_args(argv)

    op_dirs = discover_operators(args.operators or None)
    if not op_dirs:
        print("No operators found under operators/", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ext = ".zip" if args.format == "zip" else ".aegisop.tar.gz"
    packed_items: list[dict[str, Any]] = []

    compile_so = args.compile == "so"
    for op_dir in op_dirs:
        if args.gen_manifest:
            generate_manifest_for_dir(op_dir, write=True)
        manifest = validate_operator_dir(op_dir)
        out_path = args.out_dir / f"{manifest.operator_key}_{manifest.version}{ext}"
        packed, sha = pack_operator(op_dir, out_path, compile_so=compile_so)
        # Re-read manifest from the packed archive so arch reflects compiled .so target arch.
        packed_manifest = validate_archive(packed)
        rel = op_dir.relative_to(OPERATORS_DIR).as_posix()
        packed_items.append(
            {
                "path": packed,
                "operator_key": packed_manifest.operator_key,
                "name": packed_manifest.name,
                "version": packed_manifest.version,
                "role": packed_manifest.role,
                "arch": packed_manifest.arch,
                "accelerator": packed_manifest.accelerator,
                "sha256": sha,
                "size_bytes": packed.stat().st_size,
            }
        )
        mode_tag = "cython-so" if compile_so else "source"
        print(
            f"OK  {packed_manifest.operator_key}@{packed_manifest.version} "
            f"({packed_manifest.role}, {packed_manifest.arch}, {mode_tag}, {rel}) "
            f"-> {packed.name}  sha256={sha[:12]}..."
        )

    if args.bundle and len(packed_items) >= 2:
        bundle_name = args.bundle_name
        if not bundle_name.endswith(".zip"):
            bundle_name += ".zip"
        bundle_path, bundle_sha = create_bundle(packed_items, args.out_dir / bundle_name)
        print(f"BUNDLE ({len(packed_items)} operators) -> {bundle_path.name}  sha256={bundle_sha[:12]}...")

    print(f"\nPacked {len(op_dirs)} operator(s) into {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
