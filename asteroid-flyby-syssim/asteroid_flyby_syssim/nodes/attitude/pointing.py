"""Rate-limited routing between asteroid tracking and Sun-pointing commands."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from syssim.core import EmptySpec, InputPort, Node, OutputPort, input_port, output_port

from ..common import (
    identity_quaternion,
    normalize_quaternion_wxyz,
    quat_conjugate_wxyz,
    quat_from_rotvec,
    quat_multiply_wxyz,
    quat_to_rotvec,
    to_float,
    zeros,
)


@dataclass
class NodePointingRouterInputs:
    mode: InputPort[str] = input_port(str)
    q_est: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(4,))
    fine_q_cmd: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(4,))
    fine_w_cmd: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    sun_q_cmd: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(4,))
    sun_w_cmd: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))


@dataclass
class NodePointingRouterOutputs:
    q_cmd: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(4,))
    w_cmd: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(3,))


class NodePointingRouter(
    Node[NodePointingRouterInputs, NodePointingRouterOutputs, EmptySpec, EmptySpec]
):
    """Select asteroid or Sun guidance and bound commanded attitude slew rate."""

    Inputs = NodePointingRouterInputs
    Outputs = NodePointingRouterOutputs

    def __init__(self, maximum_slew_rate_deg_s=0.2, **kwargs):
        self._maximum_slew_rate = np.deg2rad(maximum_slew_rate_deg_s)
        super().__init__(**kwargs)

    def initialize(self):
        self._last_time = None
        self._previous_q = None

    def update(self, sim_time: float) -> None:
        safe = self.i.mode.read().value != "fine_track"
        q = (self.i.sun_q_cmd if safe else self.i.fine_q_cmd).read().value
        w = (self.i.sun_w_cmd if safe else self.i.fine_w_cmd).read().value
        q = identity_quaternion() if q is None else normalize_quaternion_wxyz(q)
        if self._previous_q is None:
            estimate = self.i.q_est.read().value
            self._previous_q = (
                identity_quaternion()
                if estimate is None
                else normalize_quaternion_wxyz(estimate)
            )
        dt = 0.0 if self._last_time is None else max(0.0, sim_time - self._last_time)
        rotation = quat_to_rotvec(
            quat_multiply_wxyz(quat_conjugate_wxyz(self._previous_q), q)
        )
        angle = to_float((rotation @ rotation) ** 0.5)
        if angle > self._maximum_slew_rate * dt:
            rotation *= self._maximum_slew_rate * dt / max(angle, 1e-12)
            q = normalize_quaternion_wxyz(
                quat_multiply_wxyz(self._previous_q, quat_from_rotvec(rotation))
            )
            # Retain guidance's physical target-rate command. Differentiating
            # limited, noisy attitude samples excites the rate controller.
        self._previous_q, self._last_time = q, float(sim_time)
        self.o.q_cmd.write(q, sim_time)
        self.o.w_cmd.write(zeros(3) if w is None else w, sim_time)
