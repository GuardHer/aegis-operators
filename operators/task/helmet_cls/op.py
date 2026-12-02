"""安全帽佩戴识别算子（task_ai，基于 Ultralytics，权重内置于 weights/ 目录）。"""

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

# 判定为“未戴安全帽（异常）”的常见类别名，可根据训练模型的 names 调整
ABNORMAL_LABELS = {"no_helmet", "no-helmet", "without_helmet", "head", "unhelmet", "no-hardhat", "no_hardhat"}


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
class HelmetClsParams:
    conf_threshold: float = param(
        0.55,
        label="未戴安全帽置信度",
        label_en="No-Helmet Confidence",
        description="识别为未戴安全帽的最低置信度",
        min=0.1,
        max=0.95,
        step=0.05,
    )
    head_crop_ratio: float = param(
        0.35,
        label="头部裁剪区域比例",
        label_en="Head Crop Ratio",
        description="从人体框顶部向下裁剪的比例，俯拍摄像头可适当调大",
        min=0.2,
        max=0.6,
        step=0.05,
    )


@operator_spec(
    operator_key="helmet_cls",
    version="1.0.1",
    role="task_ai",
    category="ppe",
    name="安全帽佩戴识别",
    description="消费人体检测基础算法输出的人框，自动裁剪头部区域识别是否佩戴安全帽",
    base_vram_mb=220,
    per_stream_vram_mb=16,
    base_ram_mb=160,
    inputs=[
        ImagePort("frame"),
        DetectionsPort("persons", labels=["person"]),
    ],
    outputs=[DetectionsPort("detections", labels=["helmet", "no_helmet"])],
    depends_on=[
        {
            "operator_key": "person_det",
            "from_port": "detections",
            "to_port": "persons",
            "filter_labels": ["person"],
        }
    ],
    params_model=HelmetClsParams,
)
class HelmetClassifier(BaseAIOperator):
    """基于上游人体框进行头部裁剪与安全帽分类的二级算子。"""

    thread_safe = False

    def __init__(self) -> None:
        self._model: Any = None
        self._device: str = "cpu"
        self._mock_mode: bool = True

    def load(self, load_ctx: OperatorLoadContext) -> None:
        self._device = load_ctx.device or "cpu"
        weight_dir = load_ctx.package_dir / "weights"

        candidates = [
            weight_dir / "helmet_cls.pt",
            weight_dir / "helmet_cls.onnx",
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

    def _predict_crop(self, crop: Any, conf_th: float) -> tuple[str, float, bool]:
        preds = self._model.predict(
            source=crop,
            device=self._device,
            verbose=False,
        )
        res = preds[0]

        # 情况 1：Ultralytics 分类模型（如 yolo11n-cls）
        if getattr(res, "probs", None) is not None:
            top1_idx = int(res.probs.top1)
            score = float(res.probs.top1conf.item())
            raw_label = str(res.names[top1_idx]).lower()
            is_abnormal = raw_label in ABNORMAL_LABELS and score >= conf_th
            label = "no_helmet" if is_abnormal else "helmet"
            return label, score, is_abnormal

        # 情况 2：兼容 Ultralytics 检测模型（在裁剪图内检测 helmet / head）
        if getattr(res, "boxes", None) is not None and len(res.boxes) > 0:
            best_i = int(res.boxes.conf.argmax().item())
            score = float(res.boxes.conf[best_i].item())
            cls_id = int(res.boxes.cls[best_i].item())
            raw_label = str(res.names[cls_id]).lower()
            is_abnormal = raw_label in ABNORMAL_LABELS and score >= conf_th
            label = "no_helmet" if is_abnormal else "helmet"
            return label, score, is_abnormal

        return "helmet", 0.0, False

    def infer(
        self,
        ctx: FrameContext,
        inputs: dict[str, Any],
        node_cfg: NodeConfig,
    ) -> dict[str, Any]:
        params = node_cfg.bind_params(HelmetClsParams)
        frame = ctx.frame

        # 兼容常见上游输入端口名（persons / detections）
        upstream: list[Detection] = inputs.get("persons") or inputs.get("detections") or []
        if not upstream:
            return {"detections": []}

        img = None if (self._mock_mode or self._model is None) else _extract_frame_bgr(frame)
        if img is None:
            results = [
                Detection(
                    bbox=det.bbox,
                    label="no_helmet",
                    confidence=0.88,
                    track_id=det.track_id,
                    is_abnormal=True,
                    attributes={"head_crop_ratio": f"{params.head_crop_ratio:.2f}"},
                )
                for det in upstream
                if 0.88 >= params.conf_threshold
            ]
            return {"detections": results}

        img_h, img_w = img.shape[:2]
        results: list[Detection] = []

        for det in upstream:
            x1_n, y1_n, x2_n, y2_n = det.clamped_bbox()
            x1 = max(0, min(img_w - 1, int(round(x1_n * img_w))))
            y1 = max(0, min(img_h - 1, int(round(y1_n * img_h))))
            x2 = max(x1 + 1, min(img_w, int(round(x2_n * img_w))))
            y2 = max(y1 + 1, min(img_h, int(round(y2_n * img_h))))

            head_y2 = max(y1 + 1, min(y2, y1 + int(round((y2 - y1) * params.head_crop_ratio))))
            crop = img[y1:head_y2, x1:x2]
            if crop.size == 0:
                continue

            label, score, is_abnormal = self._predict_crop(crop, params.conf_threshold)
            if score < params.conf_threshold:
                continue

            results.append(
                Detection(
                    bbox=det.bbox,
                    label=label,
                    confidence=score,
                    track_id=det.track_id,
                    is_abnormal=is_abnormal,
                    attributes={"head_crop_ratio": f"{params.head_crop_ratio:.2f}"},
                )
            )

        return {"detections": results}

    def unload(self) -> None:
        self._model = None
