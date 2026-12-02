"""人车安全距离融合逻辑算子（消费 person_det 与 vehicle_det）。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from aegis_runtime.contract import (
    BaseLogicOperator,
    Detection,
    DetectionsPort,
    FrameContext,
    NodeConfig,
    operator_spec,
    param,
)


@dataclass
class PersonVehicleDistParams:
    min_distance_norm: float = param(
        0.25,
        label="人车最小安全距离（归一化比例）",
        label_en="Min Safe Distance (Normalized)",
        description="人员与叉车中心距离小于该画面比例即判定为近距危险",
        min=0.05,
        max=0.8,
        step=0.05,
    )


@operator_spec(
    operator_key="person_vehicle_dist",
    version="v1.0.0",
    role="logic",
    category="safety",
    name="人车安全距离逻辑算子",
    description="联合消费人体检测与叉车检测结果，当人员与车辆中心归一化距离小于阈值时触发人车近距告警",
    arch="any",
    accelerator="any",
    base_vram_mb=0,
    per_stream_vram_mb=0,
    base_ram_mb=32,
    inputs=[
        DetectionsPort("persons", labels=["person"]),
        DetectionsPort("vehicles", labels=["forklift", "vehicle"]),
    ],
    outputs=[DetectionsPort("detections", labels=["forklift_proximity"])],
    depends_on=[
        {
            "operator_key": "person_det",
            "from_port": "detections",
            "to_port": "persons",
            "filter_labels": ["person"],
        },
        {
            "operator_key": "vehicle_det",
            "from_port": "detections",
            "to_port": "vehicles",
            "filter_labels": ["forklift", "vehicle"],
        },
    ],
    params_model=PersonVehicleDistParams,
)
class PersonVehicleDistanceLogic(BaseLogicOperator):
    def __init__(self) -> None:
        self._params = PersonVehicleDistParams()

    def init(self, camera_id: str, node_cfg: NodeConfig) -> None:
        self._params = node_cfg.bind_params(PersonVehicleDistParams)

    def process(self, ctx: FrameContext, inputs: dict[str, Any]) -> dict[str, Any]:
        persons: list[Detection] = inputs.get("persons") or []
        vehicles: list[Detection] = inputs.get("vehicles") or []
        alerts: list[Detection] = []

        for person in persons:
            pc = person.bottom_center()
            for vehicle in vehicles:
                vc = vehicle.bottom_center()
                dist = math.hypot(pc.x - vc.x, pc.y - vc.y)
                if dist < self._params.min_distance_norm:
                    px1, py1, px2, py2 = person.clamped_bbox()
                    vx1, vy1, vx2, vy2 = vehicle.clamped_bbox()
                    union_bbox = (min(px1, vx1), min(py1, vy1), max(px2, vx2), max(py2, vy2))
                    alerts.append(
                        Detection(
                            bbox=union_bbox,
                            label="forklift_proximity",
                            confidence=min(person.confidence, vehicle.confidence),
                            track_id=person.track_id,
                            is_abnormal=True,
                            attributes={"distance_norm": f"{dist:.3f}"},
                        )
                    )
        return {"detections": alerts}

    def reset(self) -> None:
        pass
