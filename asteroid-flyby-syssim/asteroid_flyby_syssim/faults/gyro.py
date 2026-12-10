"""Gyroscope faults grounded in Tang et al. (doi:10.1016/j.asr.2022.04.065)
and the scale-factor model of Byeon et al. (doi:10.1016/j.asr.2019.02.007)."""

from __future__ import annotations

import numpy as np
from syssim.core import NodeSystem
from syssim.fault import (
    BiasDriftFault,
    FaultMetadata,
    FaultSchedule,
    IntermittentDropoutFault,
    IntermittentSchedule,
    ScaleFault,
    resolve_fault_targets,
)


class GyroBiasDriftFault(BiasDriftFault):
    """Slowly drifting additive gyroscope rate bias."""

    def __init__(
        self,
        system: NodeSystem,
        *,
        drift_rate_rad_s2: tuple[float, float, float] = (5e-4, 0.0, 0.0),
        start_time_s: float = 1.0,
        duration_s: float = float("inf"),
    ):
        super().__init__(
            name="gyro_bias_drift",
            drift_rate=np.array(drift_rate_rad_s2, dtype=float),
            schedule=FaultSchedule(start_time_s=start_time_s, duration_s=duration_s),
            targets=resolve_fault_targets(system, ["gyroscope.bias_rad_s"]),
            metadata=FaultMetadata(
                family="gyroscope_bias_drift",
                description="Slowly drifting additive rate bias.",
                source_keys=("tang_fy4_gyro_2022",),
                parameters={"drift_rate_rad_s2": drift_rate_rad_s2},
            ),
        )


class GyroScaleErrorFault(ScaleFault):
    """Gyroscope scale-factor calibration error."""

    def __init__(
        self,
        system: NodeSystem,
        *,
        scale_errors: tuple[float, float, float] = (0.02, 0.0, 0.0),
        start_time_s: float = 1.0,
        duration_s: float = float("inf"),
    ):
        super().__init__(
            name="gyro_scale_error",
            scale=1.0,
            offset=np.array(scale_errors, dtype=float),
            schedule=FaultSchedule(start_time_s=start_time_s, duration_s=duration_s),
            targets=resolve_fault_targets(system, ["gyroscope.scale_errors"]),
            metadata=FaultMetadata(
                family="gyroscope_scale_error",
                source_keys=("byeon_sensor_parameters_2019",),
                parameters={"scale_errors": scale_errors},
            ),
        )


class GyroIntermittentDropoutFault(IntermittentDropoutFault):
    """Intermittent invalid gyroscope measurement samples."""

    def __init__(
        self,
        system: NodeSystem,
        *,
        start_time_s: float = 1.0,
        duration_s: float = float("inf"),
        period_s: float = 1.0,
        duty_cycle: float = 0.5,
    ):
        super().__init__(
            name="gyro_intermittent_dropout",
            mode="nan",
            schedule=IntermittentSchedule(
                start_time_s=start_time_s,
                duration_s=duration_s,
                period_s=period_s,
                duty_cycle=duty_cycle,
            ),
            targets=resolve_fault_targets(system, ["gyroscope.measurement"]),
            metadata=FaultMetadata(
                family="gyroscope_intermittent_dropout",
                source_keys=("tang_fy4_gyro_2022",),
                parameters={"period_s": period_s, "duty_cycle": duty_cycle},
            ),
        )
