#!/usr/bin/env python3
"""Validate and pack one or all operators under operators/ into dist/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from aegis_runtime.contract.manifest import pack_operator, validate_archive, validate_operator_dir

REPO_ROOT = Path(__file__).resolve().parents[1]
OPERATORS_DIR = REPO_ROOT / "operators"
DEFAULT_DIST_DIR = REPO_ROOT / "dist"


def discover_operators(names: list[str] | None) -> list[Path]:
    if names:
        dirs = []
        for name in names:
            d = OPERATORS_DIR / name
            if not (d / "operator.yaml").is_file():
                raise FileNotFoundError(f"operator not found: {d}")
            dirs.append(d)
        return dirs
    return sorted(
        p.parent
        for p in OPERATORS_DIR.glob("*/operator.yaml")
        if p.is_file()
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate and pack AegisVision operators.")
    parser.add_argument(
        "operators",
        nargs="*",
        help="Optional operator directory names under operators/ (default: all)",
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
    args = parser.parse_args(argv)

    op_dirs = discover_operators(args.operators or None)
    if not op_dirs:
        print("No operators found under operators/", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ext = ".zip" if args.format == "zip" else ".aegisop.tar.gz"

    for op_dir in op_dirs:
        manifest = validate_operator_dir(op_dir)
        out_path = args.out_dir / f"{manifest.operator_key}_{manifest.version}{ext}"
        packed, sha = pack_operator(op_dir, out_path)
        validate_archive(packed)
        print(f"OK  {manifest.operator_key}@{manifest.version} ({manifest.role}) -> {packed.name}  sha256={sha[:12]}...")

    print(f"\nPacked {len(op_dirs)} operator(s) into {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
