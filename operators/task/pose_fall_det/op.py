"""人员跌倒姿态识别算子（task_ai，输出 COCO-17 关键点骨架 geometry_type='keypoints'）。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from aegis_runtime.contract import (
    BaseAIOperator,
    Detection,
    DetectionsPort,
    FrameContext,
    GeometryPoint,
    ImagePort,
    NodeConfig,
    OperatorLoadContext,
    operator_spec,
    param,
)

COCO_17_NAMES = (
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
)


def _extract_frame_bgr(frame: Any) -> Any:
    try:
        import numpy as np
    except ImportError:
        return None
    for attr in ("bgr", "image", "data", "ndarray", "array"):
        val = getattr(frame, attr, None)
        if isinstance(val, np.ndarray):
            return val
    if isinstance(frame, np.ndarray):
        return frame
    return None


@dataclass
class PoseFallParams:
    conf_threshold: float = param(
        0.55,
        label="跌倒判定置信度",
        label_en="Fall Confidence Threshold",
        description="关键点检测置信度达到该阈值才参与跌倒判定",
        min=0.1,
        max=0.95,
        step=0.05,
    )
    torso_angle_deg: float = param(
        50.0,
        label="躯干倾斜角阈值（度）",
        label_en="Torso Tilt Angle (deg)",
        description="肩-髋连线与竖直方向夹角超过该角度判定为跌倒",
        min=25.0,
        max=80.0,
        step=5.0,
        unit="°",
    )


@operator_spec(
    operator_key="pose_fall_det",
    version="1.0.0",
    role="task_ai",
    category="safety",
    name="人员跌倒姿态检测",
    description="基于人体检测框提取 COCO-17 关键点骨架并计算躯干倾角，识别人员跌倒异常",
    base_vram_mb=280,
    per_stream_vram_mb=20,
    base_ram_mb=192,
    inputs=[
        ImagePort("frame"),
        DetectionsPort("persons", labels=["person"]),
    ],
    outputs=[DetectionsPort("detections", labels=["fall", "standing"])],
    depends_on=[
        {
            "operator_key": "person_det",
            "from_port": "detections",
            "to_port": "persons",
            "filter_labels": ["person"],
        }
    ],
    params_model=PoseFallParams,
)
class PoseFallDetector(BaseAIOperator):
    """支持 Ultralytics Pose 模型与开发 Mock 模式的 COCO-17 跌倒姿态算子。"""

    thread_safe = False

    def __init__(self) -> None:
        self._model: Any = None
        self._device: str = "cpu"
        self._mock_mode: bool = True

    def load(self, load_ctx: OperatorLoadContext) -> None:
        self._device = load_ctx.device or "cpu"
        weight_dir = load_ctx.package_dir / "weights"
        candidates = [
            weight_dir / "pose_fall_det.pt",
            weight_dir / "yolo11n-pose.pt",
            weight_dir / "yolov8n-pose.pt",
        ]
        weight_path = next((p for p in candidates if p.is_file()), None)
        if weight_path is None and weight_dir.is_dir():
            weight_path = next(
                (
                    p
                    for p in sorted(weight_dir.glob("*"))
                    if p.suffix.lower() in {".pt", ".onnx", ".engine"}
                ),
                None,
            )
        if weight_path is not None:
            try:
                from ultralytics import YOLO

                self._model = YOLO(str(weight_path))
                self._mock_mode = False
                return
            except ImportError:
                pass
        self._model = None
        self._mock_mode = True

    @staticmethod
    def _calc_torso_angle_deg(pts: list[GeometryPoint]) -> float:
        if len(pts) < 13:
            return 0.0
        # Mid-shoulder (5, 6) to mid-hip (11, 12)
        sx = (pts[5].x + pts[6].x) * 0.5
        sy = (pts[5].y + pts[6].y) * 0.5
        hx = (pts[11].x + pts[12].x) * 0.5
        hy = (pts[11].y + pts[12].y) * 0.5
        dx = abs(hx - sx)
        dy = abs(hy - sy)
        if dx < 1e-6 and dy < 1e-6:
            return 0.0
        return math.degrees(math.atan2(dx, max(dy, 1e-6)))

    def _mock_lying_keypoints(self, bbox: tuple[float, float, float, float]) -> list[GeometryPoint]:
        x1, y1, x2, y2 = bbox
        w = max(1e-3, x2 - x1)
        h = max(1e-3, y2 - y1)
        # Synthesize a horizontal lying COCO-17 skeleton inside bbox
        rel = [
            (0.12, 0.42),  # nose
            (0.10, 0.38),  # left_eye
            (0.10, 0.46),  # right_eye
            (0.15, 0.35),  # left_ear
            (0.15, 0.49),  # right_ear
            (0.28, 0.32),  # left_shoulder
            (0.28, 0.54),  # right_shoulder
            (0.40, 0.24),  # left_elbow
            (0.40, 0.62),  # right_elbow
            (0.50, 0.20),  # left_wrist
            (0.50, 0.68),  # right_wrist
            (0.56, 0.38),  # left_hip
            (0.56, 0.56),  # right_hip
            (0.74, 0.36),  # left_knee
            (0.74, 0.58),  # right_knee
            (0.90, 0.38),  # left_ankle
            (0.90, 0.60),  # right_ankle
        ]
        return [
            GeometryPoint(
                x=round(x1 + rx * w, 4),
                y=round(y1 + ry * h, 4),
                score=0.9,
                name=COCO_17_NAMES[i],
            )
            for i, (rx, ry) in enumerate(rel)
        ]

    def infer(
        self,
        ctx: FrameContext,
        inputs: dict[str, Any],
        node_cfg: NodeConfig,
    ) -> dict[str, Any]:
        params = node_cfg.bind_params(PoseFallParams)
        persons: list[Detection] = inputs.get("persons") or inputs.get("detections") or []
        if not persons:
            return {"detections": []}

        img = None if (self._mock_mode or self._model is None) else _extract_frame_bgr(ctx.frame)
        results: list[Detection] = []

        if img is None:
            for person in persons:
                bbox = person.clamped_bbox()
                kps = self._mock_lying_keypoints(bbox)
                angle = self._calc_torso_angle_deg(kps)
                is_fall = angle >= params.torso_angle_deg
                score = 0.89
                if score >= params.conf_threshold:
                    results.append(
                        Detection(
                            bbox=bbox,
                            label="fall" if is_fall else "standing",
                            confidence=score,
                            track_id=person.track_id,
                            is_abnormal=is_fall,
                            geometry_type="keypoints",
                            points=kps,
                            attributes={"torso_angle_deg": f"{angle:.1f}"},
                        )
                    )
            return {"detections": results}

        img_h, img_w = img.shape[:2]
        for person in persons:
            x1_n, y1_n, x2_n, y2_n = person.clamped_bbox()
            x1 = max(0, min(img_w - 1, int(round(x1_n * img_w))))
            y1 = max(0, min(img_h - 1, int(round(y1_n * img_h))))
            x2 = max(x1 + 1, min(img_w, int(round(x2_n * img_w))))
            y2 = max(y1 + 1, min(img_h, int(round(y2_n * img_h))))
            crop = img[y1:y2, x1:x2]
            if crop.size == 0:
                continue

            preds = self._model.predict(source=crop, conf=params.conf_threshold, device=self._device, verbose=False)
            if not preds or getattr(preds[0], "keypoints", None) is None or len(preds[0].keypoints.xy) == 0:
                continue

            xy = preds[0].keypoints.xy[0].cpu().numpy()
            confs = (
                preds[0].keypoints.conf[0].cpu().numpy()
                if preds[0].keypoints.conf is not None
                else [1.0] * len(xy)
            )
            kps: list[GeometryPoint] = []
            for idx, (px, py) in enumerate(xy[:17]):
                gx = min(1.0, max(0.0, (x1 + float(px)) / max(1, img_w)))
                gy = min(1.0, max(0.0, (y1 + float(py)) / max(1, img_h)))
                sc = float(confs[idx]) if idx < len(confs) else 1.0
                kps.append(GeometryPoint(x=gx, y=gy, score=sc, name=COCO_17_NAMES[idx]))

            angle = self._calc_torso_angle_deg(kps)
            is_fall = angle >= params.torso_angle_deg
            avg_conf = sum(p.score for p in kps) / max(1, len(kps))
            if avg_conf >= params.conf_threshold:
                results.append(
                    Detection(
                        bbox=(x1_n, y1_n, x2_n, y2_n),
                        label="fall" if is_fall else "standing",
                        confidence=avg_conf,
                        track_id=person.track_id,
                        is_abnormal=is_fall,
                        geometry_type="keypoints",
                        points=kps,
                        attributes={"torso_angle_deg": f"{angle:.1f}"},
                    )
                )
        return {"detections": results}

    def unload(self) -> None:
        self._model = None
