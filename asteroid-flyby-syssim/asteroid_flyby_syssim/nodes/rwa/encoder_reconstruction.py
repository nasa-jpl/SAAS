"""One-encoder analytical redundancy from measured total angular momentum.

For negligible external torque, H_I = R(q)[I w + J sum_i(a_i omega_i)] is
constant. Solve its projection onto the missing wheel axis for that speed;
unpowered but coasting wheels remain in the sum. This is conservation of angular
momentum, not a nominal motor/friction predictor. See the wheel-array dynamics in
https://ntrs.nasa.gov/api/citations/20110015369/downloads/20110015369.pdf.

The first 20 fresh samples are explicitly assumed healthy; their mean H_I is
frozen afterward, so delayed diagnosis cannot contaminate the reference. The
configured momentum error allowance covers measured attitude/rate uncertainty
and unmodeled external torque over this encounter. Orthogonal inconsistency,
stale telemetry, or more than one missing encoder invalidates reconstruction.
This finite-horizon assumption must be checked against truth during evaluation,
not used to feed truth back into the estimator.
"""

from dataclasses import dataclass

import numpy as np
from syssim.core import EmptySpec, InputPort, Node, OutputPort, input_port, output_port

from ..common import (
    TETRAHEDRAL_WHEEL_AXES,
    quat_apply_wxyz,
    quat_conjugate_wxyz,
    to_numpy,
)


@dataclass
class EncoderReconstructionInputs:
    q_est: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(4,))
    w_est: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    wheel_speed_0: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(1,))
    wheel_speed_1: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(1,))
    wheel_speed_2: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(1,))
    wheel_speed_3: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(1,))
    reconstruct_encoders: InputPort[np.ndarray] = input_port(np.ndarray, dtype=bool, shape=(4,))


@dataclass
class EncoderReconstructionOutputs:
    wheel_speed_0: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(1,))
    wheel_speed_1: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(1,))
    wheel_speed_2: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(1,))
    wheel_speed_3: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(1,))
    speed_margin_rad_s: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(4,))
    valid: OutputPort[bool] = output_port(bool)
    ready: OutputPort[bool] = output_port(bool)


class NodeEncoderReconstruction(
    Node[EncoderReconstructionInputs, EncoderReconstructionOutputs, EmptySpec, EmptySpec]
):
    Inputs = EncoderReconstructionInputs
    Outputs = EncoderReconstructionOutputs

    def __init__(self, wheel_inertia_kgm2, inertia_kgm2, speed_limit_rad_s,
                 momentum_error_bound_nms=0.0685, establishment_samples=20,
                 maximum_age_s=2.0, **kwargs):
        super().__init__(**kwargs)
        self._j = float(wheel_inertia_kgm2)
        self._inertia = np.asarray(inertia_kgm2, dtype=float)
        self._axes = np.asarray(TETRAHEDRAL_WHEEL_AXES, dtype=float)
        self._speed_limit = float(speed_limit_rad_s)
        self._bound = float(momentum_error_bound_nms)
        self._establishment = int(establishment_samples)
        self._maximum_age = float(maximum_age_s)
        if (not np.all(np.isfinite([self._j, self._bound, self._speed_limit, self._maximum_age]))
                or not np.all(np.isfinite(self._inertia))
                or self._j <= 0 or self._bound <= 0 or self._speed_limit <= 0
                or self._establishment < 1 or self._maximum_age <= 0
                or self._inertia.shape != (3,) or np.any(self._inertia <= 0)):
            raise ValueError("Positive finite inertia, bounds, and establishment are required")

    def depends(self):
        # Recovery consumes nominal readiness, which already consumes this node.
        # Apply the previous recovery mask to break that feedback cycle.
        return list(dict.fromkeys(port.source.node for port in self.iter_input_ports()
                    if port.source is not None and port.attr_name != "reconstruct_encoders"))

    def initialize(self):
        self._startup_momentum = []
        self._last_calibration_time = None
        self._reference = None
        self._last_speeds = np.zeros(4)
        self._write(0.0, self._last_speeds, np.zeros(4), False)

    def _fresh(self, port, time):
        sample = port.read()
        return (sample.value is not None and 0 <= time - sample.time <= self._maximum_age
                and np.all(np.isfinite(to_numpy(sample.value))))

    def update(self, sim_time):
        supplied_mask = self.i.reconstruct_encoders.read().value
        mask = np.zeros(4, dtype=bool) if supplied_mask is None else np.asarray(supplied_mask, dtype=bool)
        speed_ports = [getattr(self.i, f"wheel_speed_{i}") for i in range(4)]
        valid = (np.count_nonzero(mask) <= 1
                 and self._fresh(self.i.q_est, sim_time) and self._fresh(self.i.w_est, sim_time)
                 and all(self._fresh(port, sim_time) for i, port in enumerate(speed_ports) if not mask[i]))
        speeds = self._last_speeds.copy()
        margin = mask.astype(float) * self._bound / self._j
        if valid:
            q = to_numpy(self.i.q_est.read().value)
            rate = to_numpy(self.i.w_est.read().value)
            valid = 0.9 <= np.linalg.norm(q) <= 1.1
            for i, port in enumerate(speed_ports):
                if not mask[i]:
                    speeds[i] = float(to_numpy(port.read().value).reshape(-1)[0])
            if (valid and not np.any(mask) and self._reference is None
                    and self._last_calibration_time != self.i.q_est.read().time):
                momentum_b = self._inertia * rate + self._j * (speeds @ self._axes)
                self._startup_momentum.append(to_numpy(quat_apply_wxyz(q, momentum_b)))
                self._last_calibration_time = self.i.q_est.read().time
                if len(self._startup_momentum) >= self._establishment:
                    self._reference = np.mean(self._startup_momentum, axis=0)
            if valid and np.any(mask):
                valid = self._reference is not None
                if valid:
                    index = int(np.flatnonzero(mask)[0])
                    remaining = (to_numpy(quat_apply_wxyz(quat_conjugate_wxyz(q), self._reference))
                                 - self._inertia * rate - self._j * (speeds[~mask] @ self._axes[~mask]))
                    speeds[index] = remaining @ self._axes[index] / self._j
                    orthogonal = remaining - self._j * speeds[index] * self._axes[index]
                    valid = (np.linalg.norm(orthogonal) <= self._bound
                             and abs(speeds[index]) + margin[index] <= self._speed_limit)
        self._last_speeds = speeds
        self._write(sim_time, speeds, margin, bool(valid))

    def _write(self, sim_time, speeds, margin, valid):
        for i in range(4):
            getattr(self.o, f"wheel_speed_{i}").write(np.asarray([speeds[i]]), sim_time)
        self.o.speed_margin_rad_s.write(margin, sim_time)
        self.o.valid.write(valid, sim_time)
        self.o.ready.write(self._reference is not None, sim_time)
