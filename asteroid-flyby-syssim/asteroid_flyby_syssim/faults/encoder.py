"""Reaction-wheel speed-encoder fault realizations."""

from __future__ import annotations

from typing import Any

import numpy as np
from syssim.core import FaultContext, NodeSystem
from syssim.fault import (
    FaultMetadata,
    FaultSchedule,
    FaultTarget,
    IntermittentSchedule,
    TransformFault,
    resolve_fault_targets,
)


class WheelEncoderBiasFault(TransformFault):
    """Add a persistent bias to one wheel-speed measurement channel."""

    def __init__(
        self,
        system: NodeSystem,
        *,
        wheel_idx: int = 0,
        bias_rad_s: float = 50.0,
        start_time_s: float = 1.0,
        duration_s: float = float("inf"),
    ):
        self.wheel_idx = int(wheel_idx)
        self.bias_rad_s = float(bias_rad_s)
        super().__init__(
            name=f"wheel_{self.wheel_idx}_encoder_bias",
            schedule=FaultSchedule(start_time_s=start_time_s, duration_s=duration_s),
            targets=resolve_fault_targets(
                system, [f"wheel_encoder_{self.wheel_idx}.omega_measured"]
            ),
            metadata=FaultMetadata(
                family="reaction_wheel_encoder_bias",
                description=(
                    "Additive wheel-speed encoder bias affecting control and diagnosis; "
                    "plant state is unchanged."
                ),
                source_keys=("wheel_encoder_measurement_model",),
                parameters={
                    "wheel_idx": self.wheel_idx,
                    "bias_rad_s": float(bias_rad_s),
                },
            ),
        )

    def transform(
        self, value: Any, *, context: FaultContext, target: FaultTarget
    ) -> Any:
        """Add bias to the current measurement without holding it constant."""
        del context, target
        return value + self.bias_rad_s


class WheelEncoderIntermittentBiasFault(WheelEncoderBiasFault):
    """Periodically add a bias to one wheel-speed measurement channel."""

    def __init__(
        self,
        system: NodeSystem,
        *,
        wheel_idx: int = 0,
        bias_rad_s: float = 50.0,
        start_time_s: float = 1.0,
        duration_s: float = float("inf"),
        period_s: float = 2.0,
        duty_cycle: float = 0.25,
        phase_s: float = 0.0,
    ):
        super().__init__(
            system,
            wheel_idx=wheel_idx,
            bias_rad_s=bias_rad_s,
            start_time_s=start_time_s,
            duration_s=duration_s,
        )
        self.name = f"wheel_{self.wheel_idx}_encoder_intermittent_bias"
        self.schedule = IntermittentSchedule(
            start_time_s=start_time_s,
            duration_s=duration_s,
            period_s=period_s,
            duty_cycle=duty_cycle,
            phase_s=phase_s,
        )
        self.metadata = FaultMetadata(
            family="reaction_wheel_encoder_intermittent_bias",
            description=(
                "Periodic additive wheel-speed encoder bias affecting control and "
                "diagnosis; physical wheel state is unchanged."
            ),
            source_keys=("wheel_encoder_measurement_model",),
            parameters={
                "wheel_idx": self.wheel_idx,
                "bias_rad_s": self.bias_rad_s,
                "period_s": period_s,
                "duty_cycle": duty_cycle,
                "phase_s": phase_s,
            },
        )


class WheelEncoderBurstBiasFault(WheelEncoderBiasFault):
    """Seeded renewal bursts, independent of diagnosis cadence and residuals.

    Durations and gaps are uniform draws; occasional longer gaps separate
    clusters. This is a measurement-corruption hypothesis, not a calibrated
    encoder failure-rate model. Multi-window intermittent-fault motivation:
    https://doi.org/10.1016/j.jprocont.2020.07.002
    """

    def __init__(
        self,
        system: NodeSystem,
        *,
        burst_duration_s=(0.5, 1.0),
        quiet_duration_s=(0.5, 3.0),
        cluster_quiet_duration_s=(8.0, 20.0),
        cluster_end_probability=0.2,
        seed=41,
        phase_s=0.0,
        **kwargs,
    ):
        for limits in (burst_duration_s, quiet_duration_s, cluster_quiet_duration_s):
            if (
                len(limits) != 2
                or not all(np.isfinite(limits))
                or not (0 < limits[0] <= limits[1])
            ):
                raise ValueError(
                    "Burst and quiet ranges must be finite, positive, ordered pairs"
                )
        if not 0 <= cluster_end_probability <= 1:
            raise ValueError("cluster_end_probability must be in [0, 1]")
        if not np.isfinite(phase_s) or phase_s < 0:
            raise ValueError("phase_s must be finite and nonnegative")
        super().__init__(system, **kwargs)
        self.name = f"wheel_{self.wheel_idx}_encoder_burst_bias"
        self._burst_duration = tuple(burst_duration_s)
        self._quiet_duration = tuple(quiet_duration_s)
        self._cluster_quiet_duration = tuple(cluster_quiet_duration_s)
        self._cluster_end_probability = float(cluster_end_probability)
        self._seed = int(seed)
        self._phase = float(phase_s)
        self.metadata = FaultMetadata(
            family="reaction_wheel_encoder_burst_bias",
            description="Irregular clustered encoder bias; no plant or diagnosis mutation.",
            source_keys=("wheel_encoder_measurement_model", "zhao_intermittent_2020"),
            parameters={
                **self.metadata.parameters,
                "burst_duration_s": self._burst_duration,
                "quiet_duration_s": self._quiet_duration,
                "cluster_quiet_duration_s": self._cluster_quiet_duration,
                "cluster_end_probability": self._cluster_end_probability,
                "seed": self._seed,
                "phase_s": self._phase,
            },
        )

    def initialize(self):
        super().initialize()
        self._rng = np.random.default_rng(self._seed)
        self._burst_start = None
        self._burst_end = None

    def trigger(self, context: FaultContext) -> bool:
        if not super().trigger(context):
            return False
        if self._burst_start is None:
            self._burst_start = self.schedule.start_time_s + self._phase
            self._burst_end = self._burst_start + self._rng.uniform(
                *self._burst_duration
            )
        while context.time >= self._burst_end:
            gap = (
                self._cluster_quiet_duration
                if self._rng.random() < self._cluster_end_probability
                else self._quiet_duration
            )
            self._burst_start = self._burst_end + self._rng.uniform(*gap)
            self._burst_end = self._burst_start + self._rng.uniform(
                *self._burst_duration
            )
        return self._burst_start <= context.time < self._burst_end
