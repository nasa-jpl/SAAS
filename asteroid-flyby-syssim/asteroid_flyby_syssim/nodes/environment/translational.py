"""Translational flyby dynamics nodes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from syssim.core import EmptySpec, InputPort, NodeDifferential, OutputPort, input_port, output_port

from ..common import as_tensor, zeros


@dataclass
class NodeHyperbolicDynamicsInputs:
    """Input ports for hyperbolic translational dynamics."""

    gravity_accel: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    """Asteroid gravity acceleration in inertial/body-aligned frame [m/s^2]."""


@dataclass
class NodeHyperbolicDynamicsOutputs:
    """Output ports for hyperbolic translational dynamics."""

    position: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(3,))
    """Spacecraft position relative to asteroid center [m]."""
    velocity: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(3,))
    """Spacecraft velocity relative to asteroid center [m/s]."""
    gravity_error: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(3,))
    """Difference between spherical-harmonic gravity and point-mass gravity [m/s^2]."""


class NodeHyperbolicDynamics(
    NodeDifferential[np.ndarray, NodeHyperbolicDynamicsInputs, NodeHyperbolicDynamicsOutputs, EmptySpec, EmptySpec]
):
    """Translational dynamics with differentiable fixed-step torch integration."""

    Inputs = NodeHyperbolicDynamicsInputs
    Outputs = NodeHyperbolicDynamicsOutputs

    def __init__(self, x0: np.ndarray, mu: float, **kwargs):
        """Initialize translational flyby dynamics.

        Parameters
        ----------
        x0 : np.ndarray
            Initial state ``[rx, ry, rz, vx, vy, vz]``.
        mu : float
            Asteroid gravitational parameter [m^3/s^2].
        **kwargs
            Additional keyword arguments forwarded to ``NodeDifferential``.
        """
        self._mu = mu
        super().__init__(as_tensor(x0), **kwargs)
        self._i = self.i
        self._o = self.o

    def initialize(self):
        """Reset simulation time, state, and cached gravity diagnostics."""
        self._t = 0.0
        self._last_gravity_accel = zeros(3)
        self._last_gravity_error = zeros(3)
        self.reset_state()

    def reset_state(self, x0: np.ndarray | None = None, sim_time: float = 0.0):
        """Reset translational state and diagnostics.

        Parameters
        ----------
        x0 : np.ndarray, optional
            Replacement state ``[rx, ry, rz, vx, vy, vz]``.
        sim_time : float, optional
            Simulation time associated with the reset state [s].
        """
        self.state = as_tensor(self.initial_state if x0 is None else x0)
        self._t = float(sim_time)
        self._last_gravity_accel = zeros(3)
        self._last_gravity_error = zeros(3)

    def update(self, sim_time: float):
        """Integrate translational state to the requested time.

        Parameters
        ----------
        sim_time : float
            Current simulation time [s].
        """
        dt = sim_time - self._t
        if dt <= 0.0:
            return

        acc_grav = self.i.gravity_accel.read().value
        acc_grav = zeros(3) if acc_grav is None else as_tensor(acc_grav)
        if not bool(torch.all(torch.isfinite(acc_grav)).detach().cpu()):
            acc_grav = zeros(3)
        self._last_gravity_accel = acc_grav

        r = self.state[0:3]
        v = self.state[3:6]
        r_norm = torch.linalg.norm(r)
        acc_kepler = -self._mu * r / torch.clamp(r_norm, min=1e-6) ** 3
        gravity_error = acc_grav - acc_kepler
        self._last_gravity_error = gravity_error

        dt_t = as_tensor(dt)
        r_new = r + v * dt_t + 0.5 * acc_grav * dt_t * dt_t
        v_new = v + acc_grav * dt_t
        self.state = torch.cat((r_new, v_new))

        self._t = sim_time
        self.o.position.write(self.state[0:3], sim_time)
        self.o.velocity.write(self.state[3:6], sim_time)
        self.o.gravity_error.write(gravity_error, sim_time)
