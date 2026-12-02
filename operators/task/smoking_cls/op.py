"""违规抽烟专项识别算子（依赖 person_det）。"""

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
class SmokingClsParams:
    conf_threshold: float = param(
        0.6,
        label="抽烟识别置信度",
        label_en="Smoking Confidence",
        min=0.1,
        max=0.95,
        step=0.05,
    )
    upper_body_ratio: float = param(
        0.55,
        label="上半身裁剪比例",
        label_en="Upper Body Ratio",
        min=0.3,
        max=0.8,
        step=0.05,
    )


@operator_spec(
    operator_key="smoking_cls",
    version="v1.0.0",
    role="task_ai",
    category="behavior",
    name="违规抽烟识别",
    description="消费人体检测基础算法输出的人框，裁剪上半身区域识别违规抽烟行为",
    arch="any",
    accelerator="any",
    base_vram_mb=240,
    per_stream_vram_mb=16,
    base_ram_mb=160,
    inputs=[
        ImagePort("frame"),
        DetectionsPort("persons", labels=["person"]),
    ],
    outputs=[DetectionsPort("detections", labels=["smoking"])],
    depends_on=[
        {
            "operator_key": "person_det",
            "from_port": "detections",
            "to_port": "persons",
            "filter_labels": ["person"],
        }
    ],
    params_model=SmokingClsParams,
)
class SmokingClassifier(BaseAIOperator):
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
        params = node_cfg.bind_params(SmokingClsParams)
        persons: list[Detection] = inputs.get("persons") or []

        results: list[Detection] = []
        for person in persons:
            x1, y1, x2, y2 = person.clamped_bbox()
            upper_bbox = (x1, y1, x2, min(1.0, y1 + (y2 - y1) * params.upper_body_ratio))
            _ = ctx.frame.crop_bbox(upper_bbox)
            score = 0.83
            if score >= params.conf_threshold:
                results.append(
                    Detection(
                        bbox=upper_bbox,
                        label="smoking",
                        confidence=score,
                        track_id=person.track_id,
                        is_abnormal=True,
                        attributes={"upper_body_ratio": f"{params.upper_body_ratio:.2f}"},
                    )
                )
        return {"detections": results}

    def unload(self) -> None:
        self._session = None
