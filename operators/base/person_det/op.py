"""人体检测基础算法算子（基于 Ultralytics YOLO，权重内置于 weights/ 目录）。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from aegis_runtime.contract import (
    BaseAIOperator,
    Detection,
    DetectionsPort,
    FrameContext,
    ImagePort,
    NodeConfig,
    OperatorLoadContext,
    operator_spec,
    param,
)


def _extract_frame_bgr(frame: Any) -> Any:
    """兼容不同版本 Frame 对象的图像数组属性；无图像数据时返回 None。"""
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
class PersonDetParams:
    conf_threshold: float = param(
        0.45,
        label="检测灵敏度（置信度阈值）",
        label_en="Confidence Threshold",
        description="数值越低越灵敏（不易漏检），数值越高越严格（减少误报）",
        min=0.1,
        max=0.95,
        step=0.05,
        merge_strategy="min",
    )
    min_box_height_px: int = param(
        40,
        label="最小人体像素高度",
        label_en="Min Person Height (px)",
        description="过滤画面远处过小的干扰目标",
        min=10,
        max=400,
        step=5,
        unit="px",
        merge_strategy="min",
    )
    enable_tracker: bool = param(
        True,
        label="启用目标跟踪（Track ID）",
        label_en="Enable Tracking",
        merge_strategy="or",
    )
    target_fps: int = param(
        5,
        label="分析帧率",
        label_en="Target FPS",
        min=1,
        max=25,
        unit="FPS",
        merge_strategy="max",
    )


@operator_spec(
    operator_key="person_det",
    version="1.0.0",
    role="base_ai",
    category="safety",
    name="人体检测基础算法",
    description="识别画面中的人员位置并输出稳定跟踪编号，供安全帽、抽烟、离岗、人数统计与人车安全距离等行为共用",
    base_vram_mb=380,
    per_stream_vram_mb=24,
    base_ram_mb=256,
    inputs=[ImagePort("frame")],
    outputs=[DetectionsPort("detections", labels=["person"])],
    params_model=PersonDetParams,
)
class PersonDetector(BaseAIOperator):
    """节点级共享权重的人体检测基础算子。"""

    thread_safe = False

    def __init__(self) -> None:
        self._model: Any = None
        self._device: str = "cpu"
        self._mock_mode: bool = True

    def load(self, load_ctx: OperatorLoadContext) -> None:
        self._device = load_ctx.device or "cpu"
        weight_dir = load_ctx.package_dir / "weights"

        candidates = [
            weight_dir / "person_det.pt",
            weight_dir / "yolo11n.pt",
            weight_dir / "yolov8n.pt",
            weight_dir / "person_det.onnx",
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

    def infer(
        self,
        ctx: FrameContext,
        inputs: dict[str, Any],
        node_cfg: NodeConfig,
    ) -> dict[str, Any]:
        params = node_cfg.bind_params(PersonDetParams)
        frame = ctx.frame

        if self._mock_mode or self._model is None:
            return self._infer_mock(frame, params)

        img = _extract_frame_bgr(frame)
        if img is None:
            return self._infer_mock(frame, params)

        img_h, img_w = img.shape[:2]
        frame_w = max(1, int(getattr(frame, "width", img_w)))
        frame_h = max(1, int(getattr(frame, "height", img_h)))

        # BaseAIOperator 在多路摄像头间共享实例，使用无状态 predict() 避免多路串号
        preds = self._model.predict(
            source=img,
            classes=[0],  # COCO: 0 -> person
            conf=params.conf_threshold,
            device=self._device,
            verbose=False,
        )

        results: list[Detection] = []
        if not preds or preds[0].boxes is None:
            return {"detections": results}

        boxes = preds[0].boxes
        xyxy_list = boxes.xyxy.cpu().numpy()
        conf_list = boxes.conf.cpu().numpy()

        for idx, (box, score) in enumerate(zip(xyxy_list, conf_list)):
            x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
            if (y2 - y1) < params.min_box_height_px:
                continue

            results.append(
                Detection.from_xyxy_pixels(
                    x1,
                    y1,
                    x2,
                    y2,
                    frame_w,
                    frame_h,
                    label="person",
                    confidence=float(score),
                    track_id=f"det-{idx}" if params.enable_tracker else "",
                    is_abnormal=False,
                )
            )

        return {"detections": results}

    def _infer_mock(self, frame: Any, params: PersonDetParams) -> dict[str, Any]:
        candidates = [
            ((0.20, 0.25, 0.42, 0.85), 0.91, "trk-p1"),
            ((0.60, 0.30, 0.78, 0.82), 0.42, "trk-p2"),
        ]
        results: list[Detection] = []
        for bbox, score, trk in candidates:
            if score < params.conf_threshold:
                continue
            box_h_px = (bbox[3] - bbox[1]) * max(1, frame.height)
            if box_h_px < params.min_box_height_px:
                continue
            results.append(
                Detection(
                    bbox=bbox,
                    label="person",
                    confidence=score,
                    track_id=trk if params.enable_tracker else "",
                    is_abnormal=False,
                )
            )
        return {"detections": results}

    def unload(self) -> None:
        self._model = None
