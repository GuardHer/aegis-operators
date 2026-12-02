"""Unit tests for pose_fall_det keypoints operator."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from aegis_runtime.contract import (
    Detection,
    Frame,
    FrameContext,
    NodeConfig,
    OperatorLoadContext,
    validate_operator_dir,
)

OP_DIR = Path(__file__).resolve().parents[1]


def _load_op_cls():
    mod_name = "aegis_test_pose_fall_det_op"
    spec = importlib.util.spec_from_file_location(mod_name, OP_DIR / "op.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod.PoseFallDetector


def test_pose_fall_det_outputs_coco17_keypoints(tmp_path: Path) -> None:
    manifest = validate_operator_dir(OP_DIR)
    assert manifest.operator_key == "pose_fall_det"
    assert manifest.role == "task_ai"
    assert manifest.version == "1.0.0"

    op = _load_op_cls()()
    op.load(OperatorLoadContext("ver-pose-1", OP_DIR, tmp_path, "cpu", manifest.default_params()))
    try:
        frame = Frame(image=None, width=1280, height=720, timestamp_ms=1700000000000, frame_index=1)
        ctx = FrameContext(camera_id="cam-test", task_id="task-test", frame=frame)
        persons = [Detection(bbox=(0.15, 0.55, 0.75, 0.85), label="person", confidence=0.92, track_id="p1")]
        out = op.infer(
            ctx,
            {"frame": frame, "persons": persons},
            NodeConfig("cam-test", "n_pose", params={"conf_threshold": 0.55, "torso_angle_deg": 50.0}),
        )
        dets = out["detections"]
        assert len(dets) == 1
        assert dets[0].label == "fall"
        assert dets[0].is_abnormal is True
        assert dets[0].geometry_type == "keypoints"
        assert len(dets[0].points) == 17
        assert dets[0].points[0].name == "nose"
        assert all(0.0 <= p.x <= 1.0 and 0.0 <= p.y <= 1.0 for p in dets[0].points)
    finally:
        op.unload()
