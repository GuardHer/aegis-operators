#!/usr/bin/env python3
"""Validate and pack one or all operators under operators/ (including base/task/logic) into dist/."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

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
    args = parser.parse_args(argv)

    op_dirs = discover_operators(args.operators or None)
    if not op_dirs:
        print("No operators found under operators/", file=sys.stderr)
        return 1

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ext = ".zip" if args.format == "zip" else ".aegisop.tar.gz"

    for op_dir in op_dirs:
        if args.gen_manifest:
            generate_manifest_for_dir(op_dir, write=True)
        manifest = validate_operator_dir(op_dir)
        out_path = args.out_dir / f"{manifest.operator_key}_{manifest.version}{ext}"
        packed, sha = pack_operator(op_dir, out_path)
        validate_archive(packed)
        rel = op_dir.relative_to(OPERATORS_DIR).as_posix()
        print(f"OK  {manifest.operator_key}@{manifest.version} ({manifest.role}, {rel}) -> {packed.name}  sha256={sha[:12]}...")

    print(f"\nPacked {len(op_dirs)} operator(s) into {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
