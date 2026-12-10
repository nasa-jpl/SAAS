"""Attitude control nodes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from syssim.core import EmptySpec, InputPort, NodeDifferential, OutputPort, input_port, output_port

from ..common import as_tensor, error_quaternion_wxyz, identity_quaternion, zeros


@dataclass
class NodeAttitudeControllerInputs:
    """Input ports for quaternion feedback attitude control."""

    q_cmd: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(4,))
    """Commanded body-to-inertial quaternion [w, x, y, z]."""
    q: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(4,))
    """Measured or simulated body-to-inertial quaternion [w, x, y, z]."""
    w_cmd: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    """Commanded body angular velocity [rad/s]."""
    w: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    """Measured or simulated body angular velocity [rad/s]."""
    h_rw: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    """Total reaction-wheel angular momentum in body coordinates [N m s]."""


@dataclass
class NodeAttitudeControllerOutputs:
    """Output ports for quaternion feedback attitude control."""

    tau_cmd_body: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(3,))
    """Commanded body torque [N m]."""
    q_err: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(3,))
    """Vector part of the attitude error quaternion."""
    w_err: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(3,))
    """Body angular-rate tracking error [rad/s]."""


class NodeAttitudeController(
    NodeDifferential[np.ndarray, NodeAttitudeControllerInputs, NodeAttitudeControllerOutputs, EmptySpec, EmptySpec]
):
    """Quaternion feedback controller following Wie et al. (1989) Eq. (9)."""

    Inputs = NodeAttitudeControllerInputs
    Outputs = NodeAttitudeControllerOutputs

    def __init__(
        self,
        kp: float,
        kd: float,
        ki: float,
        integral_limit: float,
        inertia_kgm2: tuple[float, float, float],
        **kwargs,
    ):
        """Initialize quaternion feedback control gains and state.

        Parameters
        ----------
        kp : float
            Proportional gain scalar applied through the inertia matrix.
        kd : float
            Derivative gain scalar applied through the inertia matrix.
        ki : float
            Integral gain scalar for accumulated attitude error.
        integral_limit : float
            Absolute per-axis limit for the integral state.
        inertia_kgm2 : tuple[float, float, float]
            Principal spacecraft moments of inertia [kg m^2].
        **kwargs
            Additional keyword arguments forwarded to ``NodeDifferential``.
        """
        self._k_scalar = kp
        self._d_scalar = kd
        self._ki = ki
        self._integral_limit = integral_limit
        self._inertia_mat = torch.diag(as_tensor(inertia_kgm2))
        self._k_mat = self._k_scalar * self._inertia_mat
        self._d_mat = self._d_scalar * self._inertia_mat
        super().__init__(zeros(3), **kwargs)
        self._i = self.i
        self._o = self.o

    def initialize(self):
        """Reset controller state before simulation."""
        self._t = 0.0
        self.reset_state()

    def reset_state(self, sim_time: float = 0.0):
        """Reset the integral error accumulator.

        Parameters
        ----------
        sim_time : float, optional
            Simulation time associated with the reset state [s].
        """
        self.state = zeros(3)
        self._t = float(sim_time)

    def update(self, sim_time: float):
        """Compute commanded body torque from current command and state.

        Parameters
        ----------
        sim_time : float
            Current simulation time [s].
        """
        q_cmd_bi = self.i.q_cmd.read().value
        q_bi = self.i.q.read().value
        w_cmd_b_rps = self.i.w_cmd.read().value
        w_b_rps = self.i.w.read().value
        h_rw_b_nms = self.i.h_rw.read().value

        if q_cmd_bi is None:
            q_cmd_bi = identity_quaternion()
        if q_bi is None:
            q_bi = identity_quaternion()
        if w_cmd_b_rps is None:
            w_cmd_b_rps = zeros(3)
        if w_b_rps is None:
            w_b_rps = zeros(3)
        if h_rw_b_nms is None:
            h_rw_b_nms = zeros(3)

        q_err = error_quaternion_wxyz(q_bi_wxyz=q_bi, q_cmd_bi_wxyz=q_cmd_bi)
        q_err_vec = q_err[1:4]
        q_err_scalar = q_err[0]
        w_b_rps = as_tensor(w_b_rps)
        w_cmd_b_rps = as_tensor(w_cmd_b_rps)
        h_rw_b_nms = as_tensor(h_rw_b_nms)
        w_err_b_rps = w_b_rps - w_cmd_b_rps

        dt = sim_time - self._t
        if dt > 0.0:
            self.state = torch.clamp(self.state + q_err_vec * dt, -self._integral_limit, self._integral_limit)
        self._t = sim_time

        sign_shortest = torch.where(q_err_scalar >= 0.0, as_tensor(1.0), as_tensor(-1.0))
        gyro_term_b_nm = torch.linalg.cross(w_b_rps, self._inertia_mat @ w_b_rps + h_rw_b_nms)
        # Cancel the same-sign coupling subtracted by the plant's Euler equation.
        tau_cmd_b_nm = (
            gyro_term_b_nm
            - (self._d_mat @ w_err_b_rps)
            - sign_shortest * (self._k_mat @ q_err_vec)
            - self._ki * self.state
        )

        self.o.tau_cmd_body.write(tau_cmd_b_nm, sim_time)
        self.o.q_err.write(q_err_vec, sim_time)
        self.o.w_err.write(w_err_b_rps, sim_time)
