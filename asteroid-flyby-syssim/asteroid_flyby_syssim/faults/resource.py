"""Controlled power-generation faults for deterministic authority tests."""

from __future__ import annotations

from syssim.core import NodeSystem
from syssim.fault import (
    FaultMetadata,
    FaultSchedule,
    StuckValueFault,
    resolve_fault_targets,
)


class ResourceGenerationCapFault(StuckValueFault):
    """Cap available solar generation without exposing simulator truth to policy."""

    def __init__(
        self,
        system: NodeSystem,
        *,
        generation_cap_w: float,
        start_time_s: float,
        duration_s: float = float("inf"),
    ):
        cap = float(generation_cap_w)
        super().__init__(
            name=f"resource_generation_cap_{cap:g}w",
            value=cap,
            schedule=FaultSchedule(start_time_s=start_time_s, duration_s=duration_s),
            targets=resolve_fault_targets(
                system, ["survival_resources.generation_cap_w"]
            ),
            metadata=FaultMetadata(
                family="resource_generation_cap",
                description="Controlled loss of solar-generation capacity.",
                parameters={"generation_cap_w": cap},
            ),
        )
