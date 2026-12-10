"""Guidance and camera look-vector nodes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from syssim.core import EmptySpec, InputPort, Node, OutputPort, input_port, output_port

from ..common import (
    as_tensor,
    center_pointing_quaternion_wxyz,
    identity_quaternion,
    normalize,
    normalize_quaternion_wxyz,
    quat_apply_wxyz,
    quat_from_rotvec,
    quat_multiply_wxyz,
    to_float,
    zeros,
)


@dataclass
class NodeCenterPointingGuidanceInputs:
    """Input ports for asteroid center-pointing guidance."""

    position: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    """Spacecraft position relative to asteroid center [m]."""
    velocity: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    """Spacecraft velocity relative to asteroid center [m/s]."""


@dataclass
class NodeCenterPointingGuidanceOutputs:
    """Output ports for center-pointing guidance commands."""

    q_cmd: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(4,))
    """Commanded body-to-inertial quaternion in scalar-first order [w, x, y, z]."""
    w_cmd: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(3,))
    """Commanded body angular velocity [rad/s]."""
    look_dir_cmd: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(3,))
    """Commanded inertial look direction from spacecraft toward asteroid center."""


class NodeCenterPointingGuidance(
    Node[NodeCenterPointingGuidanceInputs, NodeCenterPointingGuidanceOutputs, EmptySpec, EmptySpec]
):
    """Generate attitude commands that keep the body boresight on asteroid center."""

    Inputs = NodeCenterPointingGuidanceInputs
    Outputs = NodeCenterPointingGuidanceOutputs

    def __init__(self, pointing_error_std_deg: float = 0.0, rng_seed: int | None = None, **kwargs):
        """Initialize the center-pointing guidance node.

        Parameters
        ----------
        pointing_error_std_deg : float, optional
            One-sigma angular error applied as a fixed inertial bias [deg].
            This represents coarse ground/ephemeris pointing uncertainty, not
            high-rate sensor noise.
        rng_seed : int or None, optional
            Seed for repeatable coarse-pointing error.
        **kwargs
            Additional keyword arguments forwarded to ``Node``.
        """
        self._pointing_error_std_rad = float(np.deg2rad(pointing_error_std_deg))
        self._rng_seed = rng_seed
        super().__init__(**kwargs)
        self._i = self.i
        self._o = self.o

    def initialize(self):
        """Initialize the previous attitude command for continuity."""
        self._q_cmd_prev_bi = identity_quaternion()
        rng = np.random.default_rng(self._rng_seed)
        error_axis = rng.normal(size=3)
        error_axis /= max(float(np.linalg.norm(error_axis)), 1e-12)
        error_angle = rng.normal(0.0, self._pointing_error_std_rad)
        self._pointing_error_q = quat_from_rotvec(error_angle * error_axis)

    def update(self, sim_time: float):
        """Generate a center-pointing attitude command.

        Parameters
        ----------
        sim_time : float
            Current simulation time [s].
        """
        position_sc_i_m = self.i.position.read().value
        velocity_sc_i_mps = self.i.velocity.read().value

        if position_sc_i_m is None or to_float(torch.linalg.norm(as_tensor(position_sc_i_m))) < 1e-8:
            look_dir_i = as_tensor([1.0, 0.0, 0.0])
            q_cmd_bi = identity_quaternion()
        else:
            look_dir_i = normalize(-position_sc_i_m)
            q_cmd_bi = center_pointing_quaternion_wxyz(
                position_sc_i_m=position_sc_i_m,
                velocity_sc_i_mps=velocity_sc_i_mps,
                prev_q_cmd_bi_wxyz=self._q_cmd_prev_bi,
            )
            q_cmd_bi = normalize_quaternion_wxyz(
                quat_multiply_wxyz(self._pointing_error_q, q_cmd_bi)
            )
            look_dir_i = normalize(quat_apply_wxyz(q_cmd_bi, [1.0, 0.0, 0.0]))
        self._q_cmd_prev_bi = q_cmd_bi

        self.o.q_cmd.write(q_cmd_bi, sim_time)
        self.o.w_cmd.write(zeros(3), sim_time)
        self.o.look_dir_cmd.write(look_dir_i, sim_time)


@dataclass
class NodeTrackingGuidanceOutputs(NodeCenterPointingGuidanceOutputs):
    """Shared coarse/optical tracking telemetry; no truth-based target emulator."""

    mode: OutputPort[str] = output_port(str)
    fine_acquired: OutputPort[bool] = output_port(bool)
    target_error_deg: OutputPort[float] = output_port(float)
    fine_noise_deg: OutputPort[float] = output_port(float)


@dataclass
class NodeLookVectorInputs:
    """Input ports for converting attitude to camera look geometry."""

    q: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(4,))
    """Body-to-inertial attitude quaternion in scalar-first order [w, x, y, z]."""
    position: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    """Spacecraft position relative to asteroid center [m]."""


@dataclass
class NodeLookVectorOutputs:
    """Output ports for camera pointing geometry."""

    look_vec: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(3,))
    """Unit camera boresight vector expressed in inertial coordinates."""
    look_target: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(3,))
    """Point in inertial/body-aligned coordinates that the camera should look at."""
    ground_truth_goal: OutputPort[np.ndarray] = output_port(
        np.ndarray, dtype=float, shape=(3,)
    )
    """Ground-truth direction from the spacecraft to the asteroid center."""


class NodeLookVector(Node[NodeLookVectorInputs, NodeLookVectorOutputs, EmptySpec, EmptySpec]):
    """Compute inertial camera look vector and target from spacecraft attitude."""

    Inputs = NodeLookVectorInputs
    Outputs = NodeLookVectorOutputs

    def __init__(self, boresight_body: tuple[float, float, float], **kwargs):
        """Initialize body-frame boresight geometry.

        Parameters
        ----------
        boresight_body : tuple[float, float, float]
            Camera boresight vector expressed in body coordinates.
        **kwargs
            Additional keyword arguments forwarded to ``Node``.
        """
        self._boresight_body = normalize(boresight_body)
        super().__init__(**kwargs)
        self._i = self.i
        self._o = self.o

    def update(self, sim_time: float):
        """Compute inertial look vector and target point.

        Parameters
        ----------
        sim_time : float
            Current simulation time [s].
        """
        q = self.i.q.read().value
        pos = self.i.position.read().value
        if q is None:
            q = identity_quaternion()
        if pos is None:
            pos = zeros(3)

        pos = as_tensor(pos)
        look_vec = normalize(quat_apply_wxyz(q, self._boresight_body))
        look_target = pos + torch.clamp(torch.linalg.norm(pos), min=1.0) * look_vec
        ground_truth_goal = normalize(-pos)

        self.o.look_vec.write(look_vec, sim_time)
        self.o.look_target.write(look_target, sim_time)
        self.o.ground_truth_goal.write(ground_truth_goal, sim_time)
