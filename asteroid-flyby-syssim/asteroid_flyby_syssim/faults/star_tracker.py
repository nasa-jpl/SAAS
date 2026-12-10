"""Star-tracker faults grounded in NASA NTRS 20080012644 (blinding) and
Byeon et al., doi:10.1016/j.asr.2019.02.007 (misalignment)."""

from __future__ import annotations

import numpy as np
from syssim.core import NodeSystem
from syssim.fault import (
    FaultMetadata,
    FaultSchedule,
    IntermittentDropoutFault,
    IntermittentSchedule,
    TransformFault,
    resolve_fault_targets,
)


class StarTrackerBlindingFault(IntermittentDropoutFault):
    """Set the measurement-valid flag false during bright-object blinding."""

    def __init__(
        self,
        system: NodeSystem,
        *,
        start_time_s: float = 1.0,
        duration_s: float = float("inf"),
        period_s: float = 60.0,
        duty_cycle: float = 1.0,
    ):
        super().__init__(
            name="star_tracker_blinding",
            mode="value",
            value=False,
            schedule=IntermittentSchedule(
                start_time_s=start_time_s,
                duration_s=duration_s,
                period_s=period_s,
                duty_cycle=duty_cycle,
            ),
            targets=resolve_fault_targets(system, ["star_tracker.valid"]),
            metadata=FaultMetadata(
                family="star_tracker_blinding",
                source_keys=("ntrs_20080012644",),
                parameters={"period_s": period_s, "duty_cycle": duty_cycle},
            ),
        )


class StarTrackerAttitudeErrorFault(TransformFault):
    """Apply a fixed small-angle misidentification/misalignment quaternion."""

    def __init__(
        self,
        system: NodeSystem,
        *,
        error_rotvec_rad: tuple[float, float, float] = (0.02, 0.0, 0.0),
        start_time_s: float = 1.0,
        duration_s: float = float("inf"),
    ):
        self._rotvec = np.asarray(error_rotvec_rad, dtype=float)
        super().__init__(
            name="star_tracker_attitude_error",
            schedule=FaultSchedule(start_time_s=start_time_s, duration_s=duration_s),
            targets=resolve_fault_targets(system, ["star_tracker.q"]),
            metadata=FaultMetadata(
                family="star_tracker_attitude_error",
                source_keys=("byeon_sensor_parameters_2019",),
                parameters={"error_rotvec_rad": error_rotvec_rad},
            ),
        )

    def transform(self, value, *, context, target):
        del context, target
        q = np.asarray(value, dtype=float).reshape(4)
        angle = float(np.linalg.norm(self._rotvec))
        delta = (
            np.array([1.0, 0.0, 0.0, 0.0])
            if angle <= 1e-12
            else np.r_[np.cos(angle / 2.0), np.sin(angle / 2.0) * self._rotvec / angle]
        )
        aw, ax, ay, az = delta
        bw, bx, by, bz = q
        result = np.array(
            [
                aw * bw - ax * bx - ay * by - az * bz,
                aw * bx + ax * bw + ay * bz - az * by,
                aw * by - ax * bz + ay * bw + az * bx,
                aw * bz + ax * by - ay * bx + az * bw,
            ]
        )
        return result / max(float(np.linalg.norm(result)), 1e-12)
