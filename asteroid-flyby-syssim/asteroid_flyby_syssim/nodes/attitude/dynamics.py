"""Rigid-body attitude dynamics nodes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from syssim.core import EmptySpec, InputPort, NodeDifferential, OutputPort, input_port, output_port

from ..common import as_tensor, normalize_quaternion_wxyz, quat_from_rotvec, quat_multiply_wxyz, zeros


@dataclass
class NodeAttitudeDynamicsInputs:
    """Input ports for rigid-body attitude dynamics."""

    tau_body: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    """External body torque applied to the spacecraft [N m]."""
    h_rw_body: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    """Reaction-wheel angular momentum in body coordinates [N m s]."""


@dataclass
class NodeAttitudeDynamicsOutputs:
    """Output ports for rigid-body attitude dynamics."""

    q: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(4,))
    """Body-to-inertial attitude quaternion in scalar-first order [w, x, y, z]."""
    w: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(3,))
    """Body angular velocity [rad/s]."""


class NodeAttitudeDynamics(
    NodeDifferential[np.ndarray, NodeAttitudeDynamicsInputs, NodeAttitudeDynamicsOutputs, EmptySpec, EmptySpec]
):
    """Rigid-body spacecraft attitude dynamics with reaction-wheel coupling."""

    Inputs = NodeAttitudeDynamicsInputs
    Outputs = NodeAttitudeDynamicsOutputs

    def __init__(self, inertia_kgm2: tuple[float, float, float], x0: np.ndarray, **kwargs):
        """Initialize the attitude dynamics node.

        Parameters
        ----------
        inertia_kgm2 : tuple[float, float, float]
            Principal moments of inertia about the body axes [kg m^2].
        x0 : np.ndarray
            Initial state ``[qw, qx, qy, qz, wx, wy, wz]``.
        **kwargs
            Additional keyword arguments forwarded to ``NodeDifferential``.
        """
        self._j = torch.diag(as_tensor(inertia_kgm2))
        self._j_inv = torch.linalg.inv(self._j)
        super().__init__(as_tensor(x0), **kwargs)
        self._i = self.i
        self._o = self.o

    def initialize(self):
        """Reset simulation time and state before a run."""
        self._t = 0.0
        self.reset_state()
        self.o.q.write(normalize_quaternion_wxyz(self.state[0:4]), 0.0)
        self.o.w.write(self.state[4:7], 0.0)

    def reset_state(self, x0: np.ndarray | None = None, sim_time: float = 0.0):
        """Reset the integrated attitude state.

        Parameters
        ----------
        x0 : np.ndarray, optional
            Replacement state ``[qw, qx, qy, qz, wx, wy, wz]``.
        sim_time : float, optional
            Simulation time associated with the reset state [s].
        """
        self.state = as_tensor(self.initial_state if x0 is None else x0)
        self._t = float(sim_time)

    def depends(self):
        # Wheel outputs describe the interval just completed, not the next one.
        # Consume their realized torque and momentum before advancing the bus;
        # the wheel differential nodes already break the control feedback cycle.
        return list(dict.fromkeys(port.source.node for port in self.iter_input_ports()
                                  if port.source is not None))

    def update(self, sim_time: float):
        """Advance attitude dynamics to the requested simulation time.

        Parameters
        ----------
        sim_time : float
            Current simulation time [s].
        """
        dt = sim_time - self._t
        if dt <= 0.0:
            return

        tau = self.i.tau_body.read().value
        h_rw = self.i.h_rw_body.read().value
        if tau is None:
            tau = zeros(3)
        if h_rw is None:
            h_rw = zeros(3)

        q = normalize_quaternion_wxyz(self.state[0:4])
        w = as_tensor(self.state[4:7])
        if not bool(torch.all(torch.isfinite(w)).detach().cpu()):
            w = zeros(3)

        tau = as_tensor(tau)
        h_rw = as_tensor(h_rw)
        if not bool(torch.all(torch.isfinite(tau)).detach().cpu()):
            tau = zeros(3)
        if not bool(torch.all(torch.isfinite(h_rw)).detach().cpu()):
            h_rw = zeros(3)

        def angular_acceleration(rate):
            return self._j_inv @ (
                tau - torch.linalg.cross(rate, self._j @ rate + h_rw)
            )

        # Bound internal RK4 steps so coarse campaign cadences do not add energy.
        integration_steps = max(1, int(np.ceil(dt / 0.5)))
        step = dt / integration_steps
        q_new, w_new = q, w
        for _ in range(integration_steps):
            k1 = angular_acceleration(w_new)
            k2 = angular_acceleration(w_new + 0.5 * step * k1)
            k3 = angular_acceleration(w_new + 0.5 * step * k2)
            k4 = angular_acceleration(w_new + step * k3)
            w_next = w_new + (step / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            q_new = normalize_quaternion_wxyz(
                quat_multiply_wxyz(
                    q_new, quat_from_rotvec(0.5 * (w_new + w_next) * step)
                )
            )
            w_new = w_next

        self.state = torch.cat((q_new, w_new))
        self._t = sim_time

        self.o.q.write(q_new, sim_time)
        self.o.w.write(w_new, sim_time)
