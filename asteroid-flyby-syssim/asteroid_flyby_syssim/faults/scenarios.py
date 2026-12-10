"""Named wheel/encoder scenarios for the baseline."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite

from syssim.core import Fault, FaultContext, NodeSystem
from syssim.fault import FaultMetadata, ScheduledFault

from .encoder import (
    WheelEncoderBiasFault,
    WheelEncoderBurstBiasFault,
    WheelEncoderIntermittentBiasFault,
)
from .wheel import (
    WheelDwellFrictionFault,
    WheelFrictionOrStallFault,
    WheelIntermittentTorqueFault,
    WheelLossOfEffectivenessFault,
)

ScenarioBuilder = Callable[[NodeSystem, "FaultScenarioParameters"], tuple[Fault, ...]]
DEFAULT_SCENARIO_START_TRUE_ANOMALY_DEG = -15.0


@dataclass(frozen=True)
class FaultScenarioParameters:
    """Controls shared by the intentionally small fault scenario set."""

    start_true_anomaly_deg: float = DEFAULT_SCENARIO_START_TRUE_ANOMALY_DEG
    duration_s: float = float("inf")
    wheel_idx: int = 0
    secondary_wheel_idx: int = 1
    secondary_fault_anomaly_offset_deg: float = 0.02
    wheel_effectiveness: float = 0.0
    encoder_bias_rad_s: float = 50.0
    friction_scale: float = 50.0
    locked_speed_rads: float | None = 0.0
    intermittent_period_s: float = 20.0
    intermittent_duty_cycle: float = 0.5
    encoder_intermittent_period_s: float = 2.0
    encoder_intermittent_duty_cycle: float = 0.25
    encoder_intermittent_phase_s: float = 0.0
    encoder_burst_duration_s: tuple[float, float] = (0.5, 1.0)
    encoder_quiet_duration_s: tuple[float, float] = (0.5, 3.0)
    encoder_cluster_quiet_duration_s: tuple[float, float] = (8.0, 20.0)
    encoder_cluster_end_probability: float = 0.2
    encoder_burst_seed: int = 41
    encoder_burst_phase_s: float = 0.0
    dwell_friction_max_scale: float = 5.0
    dwell_low_speed_rad_s: float = 5.0
    dwell_recovery_speed_rad_s: float = 15.0
    dwell_buildup_time_s: float = 60.0
    dwell_recovery_time_s: float = 30.0

    def __post_init__(self) -> None:
        if not isfinite(self.start_true_anomaly_deg) or not (
            -180.0 < self.start_true_anomaly_deg < 180.0
        ):
            raise ValueError("start_true_anomaly_deg must be in (-180, 180)")
        if self.duration_s < 0.0:
            raise ValueError("duration_s must be nonnegative")
        if not 0 <= self.wheel_idx < 4:
            raise ValueError("wheel_idx must be in [0, 3]")
        if not 0 <= self.secondary_wheel_idx < 4:
            raise ValueError("secondary_wheel_idx must be in [0, 3]")
        if (
            not isfinite(self.secondary_fault_anomaly_offset_deg)
            or self.secondary_fault_anomaly_offset_deg < 0.0
        ):
            raise ValueError("secondary_fault_anomaly_offset_deg must be nonnegative")
        if not 0.0 <= self.wheel_effectiveness <= 1.0:
            raise ValueError("wheel_effectiveness must be in [0, 1]")
        if self.intermittent_period_s <= 0.0:
            raise ValueError("intermittent_period_s must be positive")
        if not 0.0 <= self.intermittent_duty_cycle <= 1.0:
            raise ValueError("intermittent_duty_cycle must be in [0, 1]")
        if self.encoder_intermittent_period_s <= 0.0:
            raise ValueError("encoder_intermittent_period_s must be positive")
        if not 0.0 <= self.encoder_intermittent_duty_cycle <= 1.0:
            raise ValueError("encoder_intermittent_duty_cycle must be in [0, 1]")


@dataclass(frozen=True)
class TrueAnomalyFaultSchedule:
    """Geometry-based onset with an optional time-based active duration."""

    start_true_anomaly_deg: float
    duration_s: float


class TrueAnomalyOnsetFault(Fault):
    """Gate an existing fault on the simulated osculating true anomaly."""

    def __init__(self, child: ScheduledFault, start_true_anomaly_deg: float):
        super().__init__(name=child.name, targets=child.targets)
        self._child = child
        self._start_true_anomaly_deg = float(start_true_anomaly_deg)
        self._onset_time_s: float | None = None
        child_schedule = child.schedule
        self.schedule = TrueAnomalyFaultSchedule(
            start_true_anomaly_deg=self._start_true_anomaly_deg,
            duration_s=float(child_schedule.duration_s),
        )
        child_metadata = child.metadata
        self.metadata = FaultMetadata(
            family=child_metadata.family,
            description=child_metadata.description,
            source_keys=child_metadata.source_keys,
            parameters={
                **child_metadata.parameters,
                "start_true_anomaly_deg": self._start_true_anomaly_deg,
            },
        )

    def initialize(self) -> None:
        super().initialize()
        self._child.initialize()
        self._onset_time_s = None

    def trigger(self, context: FaultContext) -> bool:
        if self._onset_time_s is None:
            sample = context.samples.get("mission_phase.true_anomaly_deg")
            if sample is None or sample.value is None:
                return False
            try:
                true_anomaly_deg = float(sample.value)
            except (TypeError, ValueError):
                return False
            if not isfinite(true_anomaly_deg):
                return False
            if true_anomaly_deg < self._start_true_anomaly_deg:
                return False
            self._onset_time_s = context.time
            self._child.schedule.start_time_s = context.time
        child_context = FaultContext(
            context.system, self._child, context.time, self._child.targets
        )
        return self._child.evaluate(child_context)

    def mutate(self, context: FaultContext) -> None:
        self._child.mutate(
            FaultContext(context.system, self._child, context.time, context.targets)
        )


def _parameters(supplied: FaultScenarioParameters | None) -> FaultScenarioParameters:
    return supplied or FaultScenarioParameters()


def _at_anomaly(fault: ScheduledFault, true_anomaly_deg: float) -> Fault:
    return TrueAnomalyOnsetFault(fault, true_anomaly_deg)


def _none(system, parameters):
    del system, parameters
    return ()


def _wheel_loss(system, supplied):
    p = _parameters(supplied)
    return (
        _at_anomaly(
            WheelLossOfEffectivenessFault(
                system,
                wheel_idx=p.wheel_idx,
                effectiveness=p.wheel_effectiveness,
                duration_s=p.duration_s,
            ),
            p.start_true_anomaly_deg,
        ),
    )


def _wheel_friction(system, supplied):
    p = _parameters(supplied)
    return (
        _at_anomaly(
            WheelFrictionOrStallFault(
                system,
                wheel_idx=p.wheel_idx,
                friction_scale=p.friction_scale,
                locked_speed_rads=p.locked_speed_rads,
                duration_s=p.duration_s,
            ),
            p.start_true_anomaly_deg,
        ),
    )


def _wheel_intermittent(system, supplied):
    p = _parameters(supplied)
    return (
        _at_anomaly(
            WheelIntermittentTorqueFault(
                system,
                wheel_idx=p.wheel_idx,
                duration_s=p.duration_s,
                period_s=p.intermittent_period_s,
                duty_cycle=p.intermittent_duty_cycle,
            ),
            p.start_true_anomaly_deg,
        ),
    )


def _encoder_bias(system, supplied):
    p = _parameters(supplied)
    return (
        _at_anomaly(
            WheelEncoderBiasFault(
                system,
                wheel_idx=p.wheel_idx,
                bias_rad_s=p.encoder_bias_rad_s,
                duration_s=p.duration_s,
            ),
            p.start_true_anomaly_deg,
        ),
    )


def _wheel_actuator_encoder_compound(system, supplied):
    p = _parameters(supplied)
    return (
        _at_anomaly(
            WheelFrictionOrStallFault(
                system,
                wheel_idx=p.wheel_idx,
                friction_scale=p.friction_scale,
                locked_speed_rads=p.locked_speed_rads,
                duration_s=p.duration_s,
            ),
            p.start_true_anomaly_deg,
        ),
        _at_anomaly(
            WheelEncoderBiasFault(
                system,
                wheel_idx=p.wheel_idx,
                bias_rad_s=p.encoder_bias_rad_s,
                duration_s=p.duration_s,
            ),
            p.start_true_anomaly_deg,
        ),
    )


def _wheel_rapid_double_failure(system, supplied):
    p = _parameters(supplied)
    if p.secondary_wheel_idx == p.wheel_idx:
        raise ValueError("secondary_wheel_idx must differ from wheel_idx")
    return tuple(
        _at_anomaly(
            WheelLossOfEffectivenessFault(
                system,
                wheel_idx=wheel_idx,
                effectiveness=p.wheel_effectiveness,
                duration_s=p.duration_s,
            ),
            onset_true_anomaly_deg,
        )
        for wheel_idx, onset_true_anomaly_deg in (
            (p.wheel_idx, p.start_true_anomaly_deg),
            (
                p.secondary_wheel_idx,
                p.start_true_anomaly_deg + p.secondary_fault_anomaly_offset_deg,
            ),
        )
    )


def _encoder_intermittent_bias(system, supplied):
    p = _parameters(supplied)
    return (
        _at_anomaly(
            WheelEncoderIntermittentBiasFault(
                system,
                wheel_idx=p.wheel_idx,
                bias_rad_s=p.encoder_bias_rad_s,
                duration_s=p.duration_s,
                period_s=p.encoder_intermittent_period_s,
                duty_cycle=p.encoder_intermittent_duty_cycle,
                phase_s=p.encoder_intermittent_phase_s,
            ),
            p.start_true_anomaly_deg,
        ),
    )


def _encoder_burst_bias(system, supplied):
    p = _parameters(supplied)
    return (
        _at_anomaly(
            WheelEncoderBurstBiasFault(
                system,
                wheel_idx=p.wheel_idx,
                bias_rad_s=p.encoder_bias_rad_s,
                duration_s=p.duration_s,
                burst_duration_s=p.encoder_burst_duration_s,
                quiet_duration_s=p.encoder_quiet_duration_s,
                cluster_quiet_duration_s=p.encoder_cluster_quiet_duration_s,
                cluster_end_probability=p.encoder_cluster_end_probability,
                seed=p.encoder_burst_seed,
                phase_s=p.encoder_burst_phase_s,
            ),
            p.start_true_anomaly_deg,
        ),
    )


def _wheel_dwell_friction(system, supplied):
    p = _parameters(supplied)
    return (
        _at_anomaly(
            WheelDwellFrictionFault(
                system,
                wheel_idx=p.wheel_idx,
                duration_s=p.duration_s,
                max_scale=p.dwell_friction_max_scale,
                low_speed_rad_s=p.dwell_low_speed_rad_s,
                recovery_speed_rad_s=p.dwell_recovery_speed_rad_s,
                buildup_time_s=p.dwell_buildup_time_s,
                recovery_time_s=p.dwell_recovery_time_s,
            ),
            p.start_true_anomaly_deg,
        ),
    )


FAULT_SCENARIOS: dict[str, ScenarioBuilder] = {
    "none": _none,
    "wheel_loss_of_effectiveness": _wheel_loss,
    "wheel_friction_or_stall": _wheel_friction,
    "wheel_intermittent_torque": _wheel_intermittent,
    "wheel_encoder_bias": _encoder_bias,
    "wheel_actuator_encoder_compound": _wheel_actuator_encoder_compound,
    "wheel_rapid_double_failure": _wheel_rapid_double_failure,
    "wheel_encoder_intermittent_bias": _encoder_intermittent_bias,
    "wheel_encoder_burst_bias": _encoder_burst_bias,
    "wheel_dwell_friction": _wheel_dwell_friction,
}


def list_fault_scenarios() -> tuple[str, ...]:
    return tuple(FAULT_SCENARIOS)


def apply_fault_scenario(
    system: NodeSystem,
    name: str,
    *,
    parameters: FaultScenarioParameters | None = None,
) -> tuple[Fault, ...]:
    """Register one supported anomaly-triggered scenario."""
    if name not in FAULT_SCENARIOS:
        raise ValueError(
            f"Unknown fault scenario {name!r}. Available scenarios: "
            + ", ".join(list_fault_scenarios())
        )
    faults = FAULT_SCENARIOS[name](system, _parameters(parameters))
    if faults:
        system.add_faults(faults)
    return faults
