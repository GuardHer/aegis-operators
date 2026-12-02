"""Unit tests for person_det operator."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from aegis_runtime.contract import (
    Frame,
    FrameContext,
    NodeConfig,
    OperatorLoadContext,
    validate_operator_dir,
)

OP_DIR = Path(__file__).resolve().parents[1]


def _load_op_cls():
    mod_name = "aegis_test_person_det_op"
    spec = importlib.util.spec_from_file_location(mod_name, OP_DIR / "op.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod.PersonDetector


def test_person_det_manifest_and_infer(tmp_path: Path) -> None:
    manifest = validate_operator_dir(OP_DIR)
    assert manifest.operator_key == "person_det"
    assert manifest.role == "base_ai"

    op = _load_op_cls()()
    op.load(OperatorLoadContext("ver-1", OP_DIR, tmp_path, "cpu", manifest.default_params()))
    try:
        frame = Frame(image=None, width=1280, height=720, timestamp_ms=1700000000000, frame_index=1)
        ctx = FrameContext(camera_id="cam-test", task_id="task-test", frame=frame)
        out = op.infer(ctx, {"frame": frame}, NodeConfig("cam-test", "n1", params={"conf_threshold": 0.5}))
        dets = out["detections"]
        assert len(dets) == 1
        assert dets[0].label == "person"
        assert dets[0].track_id == "trk-p1"
    finally:
        op.unload()
