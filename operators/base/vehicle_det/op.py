"""叉车与车辆检测基础算法算子。"""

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
class VehicleDetParams:
    conf_threshold: float = param(
        0.45,
        label="检测灵敏度（置信度阈值）",
        label_en="Confidence Threshold",
        min=0.1,
        max=0.95,
        step=0.05,
        merge_strategy="min",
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
    operator_key="vehicle_det",
    version="v1.0.0",
    role="base_ai",
    category="safety",
    name="叉车与车辆检测基础算法",
    description="识别车间内的叉车与机动车辆目标，供人车近距预警与禁区闯入等行为共用",
    arch="any",
    accelerator="any",
    base_vram_mb=360,
    per_stream_vram_mb=24,
    base_ram_mb=256,
    inputs=[ImagePort("frame")],
    outputs=[DetectionsPort("detections", labels=["forklift", "vehicle"])],
    params_model=VehicleDetParams,
)
class VehicleDetector(BaseAIOperator):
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
        params = node_cfg.bind_params(VehicleDetParams)
        results: list[Detection] = []
        if 0.88 >= params.conf_threshold:
            results.append(
                Detection(
                    bbox=(0.45, 0.35, 0.72, 0.86),
                    label="forklift",
                    confidence=0.88,
                    track_id="trk-v1",
                    is_abnormal=False,
                )
            )
        return {"detections": results}

    def unload(self) -> None:
        self._session = None
