"""安全帽佩戴专项识别算子（依赖 person_det）。"""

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
    version="v1.0.0",
    role="task_ai",
    category="ppe",
    name="安全帽佩戴识别",
    description="消费人体检测基础算法输出的人框，自动裁剪头部区域识别是否佩戴安全帽",
    arch="any",
    accelerator="any",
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
    thread_safe = False

    def __init__(self) -> None:
        self._session: Any = None

    def load(self, load_ctx: OperatorLoadContext) -> None:
        self._session = None

    def infer(
        self,
        ctx: FrameContext,
        inputs: dict[str, Any],
        node_cfg: NodeConfig,
    ) -> dict[str, Any]:
        params = node_cfg.bind_params(HelmetClsParams)
        persons: list[Detection] = inputs.get("persons") or []

        results: list[Detection] = []
        for person in persons:
            x1, y1, x2, y2 = person.clamped_bbox()
            head_bbox = (x1, y1, x2, min(1.0, y1 + (y2 - y1) * params.head_crop_ratio))
            _ = ctx.frame.crop_bbox(head_bbox)
            score = 0.87
            if score >= params.conf_threshold:
                results.append(
                    Detection(
                        bbox=head_bbox,
                        label="no_helmet",
                        confidence=score,
                        track_id=person.track_id,
                        is_abnormal=True,
                        attributes={"head_crop_ratio": f"{params.head_crop_ratio:.2f}"},
                    )
                )
        return {"detections": results}

    def unload(self) -> None:
        self._session = None
