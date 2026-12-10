"""Literature-grounded reaction-wheel fault realizations.

Loss of effectiveness follows Kumar et al.
(doi:10.1016/j.actaastro.2018.05.004), temporal profiles follow Rahimi et al.
(doi:10.1016/j.actaastro.2017.02.003), and the bearing-friction model is
motivated by Carrara (doi:10.1155/2013/249674).
"""

from __future__ import annotations

import numpy as np
from syssim.core import FaultContext, NodeSystem
from syssim.fault import (
    CorrelatedFaultGroup,
    FaultMetadata,
    FaultSchedule,
    IntermittentDropoutFault,
    IntermittentSchedule,
    ScaleFault,
    StuckValueFault,
    resolve_fault_targets,
)


class WheelLossOfEffectivenessFault(ScaleFault):
    """Reduced reaction-wheel torque authority."""

    def __init__(
        self,
        system: NodeSystem,
        *,
        wheel_idx: int = 0,
        effectiveness: float = 0.25,
        start_time_s: float = 1.0,
        duration_s: float = float("inf"),
    ):
        self.wheel_idx = int(wheel_idx)
        super().__init__(
            name=f"wheel_{self.wheel_idx}_loss_of_effectiveness",
            scale=float(effectiveness),
            schedule=FaultSchedule(start_time_s=start_time_s, duration_s=duration_s),
            targets=resolve_fault_targets(
                system, [f"wheel_{self.wheel_idx}.torque_effectiveness"]
            ),
            metadata=FaultMetadata(
                family="reaction_wheel_loss_of_effectiveness",
                description="Reduced reaction-wheel torque authority.",
                source_keys=("kumar_rw_loe_2018",),
                parameters={
                    "wheel_idx": self.wheel_idx,
                    "effectiveness": effectiveness,
                },
            ),
        )


class WheelFrictionOrStallFault(CorrelatedFaultGroup):
    """Common wheel health degradation affecting friction and optional locked speed."""

    def __init__(
        self,
        system: NodeSystem,
        *,
        wheel_idx: int = 0,
        start_time_s: float = 1.0,
        duration_s: float = float("inf"),
        friction_scale: float = 5.0,
        locked_speed_rads: float | None = None,
    ):
        schedule = FaultSchedule(start_time_s=start_time_s, duration_s=duration_s)
        children = [
            ScaleFault(
                name=f"wheel_{wheel_idx}_friction_growth",
                scale=float(friction_scale),
                schedule=schedule,
                targets=resolve_fault_targets(
                    system, [f"wheel_{wheel_idx}.friction_scale"]
                ),
                metadata=FaultMetadata(
                    family="reaction_wheel_friction_growth",
                    source_keys=("carrara_rw_friction_2013",),
                    parameters={
                        "wheel_idx": wheel_idx,
                        "friction_scale": friction_scale,
                    },
                ),
            )
        ]
        if locked_speed_rads is not None:
            children.append(
                StuckValueFault(
                    name=f"wheel_{wheel_idx}_locked_speed",
                    value=float(locked_speed_rads),
                    schedule=schedule,
                    targets=resolve_fault_targets(
                        system, [f"wheel_{wheel_idx}.locked_speed_rads"]
                    ),
                    metadata=FaultMetadata(
                        family="reaction_wheel_stall",
                        source_keys=("kumar_rw_loe_2018", "carrara_rw_friction_2013"),
                        parameters={
                            "wheel_idx": wheel_idx,
                            "locked_speed_rads": locked_speed_rads,
                        },
                    ),
                )
            )
        super().__init__(
            children,
            name=f"wheel_{wheel_idx}_friction_or_stall",
            schedule=schedule,
            metadata=FaultMetadata(
                family="reaction_wheel_friction_or_stall",
                description="Wheel friction growth with optional stall.",
                source_keys=("carrara_rw_friction_2013",),
                parameters={"wheel_idx": wheel_idx},
            ),
        )


class WheelIntermittentTorqueFault(IntermittentDropoutFault):
    """Intermittently remove motor torque authority from one wheel."""

    def __init__(
        self,
        system: NodeSystem,
        *,
        wheel_idx: int = 0,
        start_time_s: float = 1.0,
        duration_s: float = float("inf"),
        period_s: float = 60.0,
        duty_cycle: float = 0.5,
    ):
        self.wheel_idx = int(wheel_idx)
        super().__init__(
            name=f"wheel_{self.wheel_idx}_intermittent_torque",
            mode="value",
            value=np.zeros(1, dtype=float),
            schedule=IntermittentSchedule(
                start_time_s=start_time_s,
                duration_s=duration_s,
                period_s=period_s,
                duty_cycle=duty_cycle,
            ),
            targets=resolve_fault_targets(system, [f"wheel_{self.wheel_idx}.tau_cmd"]),
            metadata=FaultMetadata(
                family="reaction_wheel_intermittent_torque",
                source_keys=("rahimi_rw_temporal_2017",),
                parameters={
                    "wheel_idx": self.wheel_idx,
                    "period_s": period_s,
                    "duty_cycle": duty_cycle,
                },
            ),
        )


class WheelDwellFrictionFault(ScaleFault):
    """Bounded, operating-history-dependent drag in an already degraded bearing.

    z grows toward one while 0 < |omega| < low_speed, decays toward zero above
    recovery_speed, and holds between these bands (including a stopped rotor).
    friction_scale = 1 + (max_scale - 1) z. Exact exponential updates avoid
    timestep-dependent health-state integration. Truth speed drives ONLY the
    plant fault; downstream consumers receive the existing measured telemetry.

    Cassini motivates the mechanism, not these illustrative magnitudes/times:
    https://llis.nasa.gov/lesson/1416. This does not accelerate lifetime wear.
    """

    def __init__(
        self,
        system: NodeSystem,
        *,
        wheel_idx=0,
        max_scale=5.0,
        low_speed_rad_s=5.0,
        recovery_speed_rad_s=15.0,
        buildup_time_s=60.0,
        recovery_time_s=30.0,
        start_time_s=1.0,
        duration_s=float("inf"),
    ):
        values = (
            max_scale,
            low_speed_rad_s,
            recovery_speed_rad_s,
            buildup_time_s,
            recovery_time_s,
        )
        if not all(np.isfinite(values)) or not (
            max_scale >= 1
            and 0 < low_speed_rad_s < recovery_speed_rad_s
            and buildup_time_s > 0
            and recovery_time_s > 0
        ):
            raise ValueError(
                "Dwell friction needs scale >= 1, ordered positive speeds and positive times"
            )
        self._speed_port = resolve_fault_targets(system, [f"wheel_{wheel_idx}.omega"])[
            0
        ]
        self._max_scale = float(max_scale)
        self._low_speed = float(low_speed_rad_s)
        self._recovery_speed = float(recovery_speed_rad_s)
        self._buildup_time = float(buildup_time_s)
        self._recovery_time = float(recovery_time_s)
        super().__init__(
            name=f"wheel_{wheel_idx}_dwell_friction",
            scale=1.0,
            schedule=FaultSchedule(start_time_s=start_time_s, duration_s=duration_s),
            targets=resolve_fault_targets(
                system, [f"wheel_{wheel_idx}.friction_scale"]
            ),
            metadata=FaultMetadata(
                family="reaction_wheel_dwell_friction",
                description="Low-speed dwell builds reversible excess bearing drag.",
                source_keys=("cassini_low_speed_drag_2004",),
                parameters={
                    "wheel_idx": wheel_idx,
                    "max_scale": max_scale,
                    "low_speed_rad_s": low_speed_rad_s,
                    "recovery_speed_rad_s": recovery_speed_rad_s,
                    "buildup_time_s": buildup_time_s,
                    "recovery_time_s": recovery_time_s,
                },
            ),
        )

    def initialize(self):
        # Parameter faults persist unless explicitly restored (unlike outputs,
        # which their producer rewrites). Restore our own baseline on reuse.
        self._restore_scale()
        super().initialize()
        self.degradation = 0.0
        self.scale = 1.0
        self._last_time = None

    def trigger(self, context: FaultContext) -> bool:
        if not super().trigger(context):
            if self._last_time is not None:
                self._restore_scale()
                self._last_time = None
                self.degradation = 0.0
                self.scale = 1.0
            return False
        dt = (
            0.0 if self._last_time is None else max(0.0, context.time - self._last_time)
        )
        self._last_time = context.time
        speed = self._speed_port.read().value
        if speed is not None:
            speed = abs(float(speed[0]))
            if 1e-9 < speed < self._low_speed:
                self.degradation = 1 - (1 - self.degradation) * np.exp(
                    -dt / self._buildup_time
                )
            elif speed >= self._recovery_speed:
                self.degradation *= np.exp(-dt / self._recovery_time)
        self.scale = 1 + (self._max_scale - 1) * self.degradation
        return True

    def _restore_scale(self):
        for target in self.targets:
            if id(target) in self._base_by_target:
                target.set(self._base_by_target[id(target)])
