"""Reaction wheel torque allocation and aggregation nodes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from syssim.core import (
    EmptySpec,
    InputPort,
    Node,
    NodeDifferential,
    NodeParameter,
    OutputPort,
    input_port,
    output_port,
    parameter,
)

from ..common import TETRAHEDRAL_WHEEL_AXES, as_tensor, normalize, to_float, zeros
from .wheel_dynamics import implicit_wheel_speed, motor_lag_step


@dataclass
class ReactionWheelConfig:
    """Wheel drive, friction, capacity and momentum-balancing parameters."""

    enabled_wheels: tuple[bool, bool, bool, bool] = (True, True, True, True)
    wheel_inertia_kgm2: tuple[float, float, float] = (
        2.0 / (6000.0 * 2.0 * np.pi / 60.0),
    ) * 3
    torque_max_nm: tuple[float, float, float] = (0.12,) * 3
    wheel_speed_max_rads: tuple[float, float, float] = (
        6000.0 * 2.0 * np.pi / 60.0,
    ) * 3
    momentum_max_nms: tuple[float, float, float] = (2.0,) * 3
    command_lag_tau_s: float = 0.05
    viscous_friction_nms: float = 1.0e-5
    coulomb_friction_nm: float = 2.0e-5
    momentum_balance_gain_s_inv: float = 0.02
    initial_speed_rad_s: tuple[float, ...] = (0.,)*4
    nominal_speed_bias_rad_s: tuple[float, ...] = (0.,)*4


@dataclass
class NodeTorqueAllocatorInputs:
    """Input ports for wheel torque allocation."""

    tau_cmd_body: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(3,)
    )
    """Commanded spacecraft body torque [N m]."""
    enabled_wheels: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=bool, shape=(4,)
    )
    """Boolean availability mask for the four reaction wheels."""
    wheel_bias_target_rad_s: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(4,))
    wheel_speed_0: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(1,)
    )
    wheel_speed_1: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(1,)
    )
    wheel_speed_2: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(1,)
    )
    wheel_speed_3: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(1,)
    )


@dataclass
class NodeTorqueAllocatorOutputs:
    """Output ports for wheel torque allocation."""

    tau_cmd_wheel: OutputPort[np.ndarray] = output_port(
        np.ndarray, dtype=float, shape=(4,)
    )
    """Four-wheel scalar torque command vector [N m]."""
    enabled_wheels_applied: OutputPort[np.ndarray] = output_port(
        np.ndarray, dtype=bool, shape=(4,)
    )
    """Applied wheel-drive enable command for telemetry and power modeling."""


class NodeTorqueAllocator(
    Node[NodeTorqueAllocatorInputs, NodeTorqueAllocatorOutputs, EmptySpec, EmptySpec]
):
    """Allocate body torque while damping redundant stored momentum.

    The null-space term changes individual wheel momentum without changing the
    requested body torque, a standard reaction-wheel-array saturation-management
    mechanism: https://ntrs.nasa.gov/api/citations/20110015369/downloads/20110015369.pdf
    """

    Inputs = NodeTorqueAllocatorInputs
    Outputs = NodeTorqueAllocatorOutputs

    def __init__(
        self,
        enabled_wheels: tuple[bool, bool, bool, bool] = (True, True, True, True),
        wheel_inertia_kgm2: float = 1.0,
        torque_max_nm: float = float("inf"),
        momentum_balance_gain_s_inv: float = 0.0,
        nominal_speed_bias_rad_s: tuple = (0.,)*4,
        **kwargs,
    ):
        """Initialize the torque allocator node.

        Parameters
        ----------
        **kwargs
            Additional keyword arguments forwarded to ``Node``.
        """
        self._default_enabled = tuple(bool(value) for value in enabled_wheels)
        self._wheel_inertia = float(wheel_inertia_kgm2)
        self._torque_max = float(torque_max_nm)
        self._momentum_balance_gain = float(momentum_balance_gain_s_inv)
        self._nominal_speed_bias = nominal_speed_bias_rad_s
        super().__init__(**kwargs)
        self._i = self.i
        self._o = self.o
        self._cached_enabled: torch.Tensor | None = None
        self._cached_allocation: torch.Tensor | None = None
        self._cached_null_projection: torch.Tensor | None = None

    def update(self, sim_time: float):
        """Allocate a body torque command to tetrahedral wheel axes.

        Parameters
        ----------
        sim_time : float
            Current simulation time [s].
        """
        tau_cmd_body = self.i.tau_cmd_body.read().value
        enabled_wheels = self.i.enabled_wheels.read().value
        if tau_cmd_body is None:
            tau_cmd_body = zeros(3)
        tau_cmd_body = as_tensor(tau_cmd_body)
        enabled = torch.as_tensor(
            self._default_enabled, dtype=torch.bool, device=tau_cmd_body.device
        )
        if enabled_wheels is not None:
            enabled = torch.as_tensor(
                enabled_wheels, dtype=torch.bool, device=tau_cmd_body.device
            ).reshape(4)

        if self._cached_enabled is None or not torch.equal(
            enabled, self._cached_enabled
        ):
            self._cached_enabled = enabled.clone()
            active_axes = as_tensor(TETRAHEDRAL_WHEEL_AXES, device=tau_cmd_body.device)[
                enabled
            ].T
            if torch.any(enabled):
                self._cached_allocation = torch.linalg.pinv(active_axes)
                active_count = int(torch.count_nonzero(enabled).item())
                self._cached_null_projection = (
                    torch.eye(
                        active_count,
                        dtype=tau_cmd_body.dtype,
                        device=tau_cmd_body.device,
                    )
                    - self._cached_allocation @ active_axes
                )
            else:
                self._cached_allocation = None
                self._cached_null_projection = None

        wheel_commands = zeros(4, device=tau_cmd_body.device)
        if self._cached_allocation is not None:
            primary = -self._cached_allocation @ tau_cmd_body
            if np.isfinite(self._torque_max):
                primary_peak = torch.max(torch.abs(primary))
                primary_scale = torch.clamp(
                    as_tensor(self._torque_max, device=tau_cmd_body.device)
                    / torch.clamp(primary_peak, min=1e-12),
                    max=1.0,
                )
                primary = primary * primary_scale

            speeds = []
            for index in range(4):
                value = getattr(self.i, f"wheel_speed_{index}").read().value
                speeds.append(
                    as_tensor(0.0, device=tau_cmd_body.device)
                    if value is None
                    else as_tensor(value, device=tau_cmd_body.device).reshape(-1)[0]
                )
            momentum = self._wheel_inertia * torch.stack(speeds)[enabled]
            bias = self.i.wheel_bias_target_rad_s.read().value
            bias = as_tensor(self._nominal_speed_bias if bias is None else bias, device=tau_cmd_body.device)
            null_torque = (
                -self._momentum_balance_gain * self._cached_null_projection
                @ (momentum-self._wheel_inertia*bias[enabled])
            )
            # Preserve the requested body-torque direction while limiting the
            # body-neutral momentum-balancing term to available motor headroom.
            if np.isfinite(self._torque_max):
                headroom = torch.clamp(
                    as_tensor(self._torque_max, device=tau_cmd_body.device)
                    - torch.max(torch.abs(primary)),
                    min=0.0,
                )
                null_scale = torch.clamp(
                    headroom
                    / torch.clamp(torch.max(torch.abs(null_torque)), min=1e-12),
                    max=1.0,
                )
            else:
                null_scale = as_tensor(1.0, device=tau_cmd_body.device)
            wheel_commands[enabled] = primary + null_scale * null_torque
        self.o.tau_cmd_wheel.write(wheel_commands, sim_time)
        self.o.enabled_wheels_applied.write(enabled, sim_time)


@dataclass
class NodeReactionWheelInputs:
    """Input ports for a single reaction wheel."""

    tau_cmd: InputPort[np.ndarray] = input_port(np.ndarray)
    """Wheel torque command vector or scalar command [N m]."""
    enabled_wheels: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=bool, shape=(4,)
    )
    """Applied wheel-drive enable command; an unconnected input enables the drive."""


@dataclass
class NodeReactionWheelOutputs:
    """Output ports for a single reaction wheel."""

    h_rw: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(3,))
    """Wheel angular momentum contribution in body coordinates [N m s]."""
    tau_rw: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(3,))
    """Body torque from the wheel including disturbance terms [N m]."""
    omega: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(1,))
    """Wheel angular speed [rad/s]."""
    wheel_torque: OutputPort[float] = output_port(float)
    """Effective scalar motor torque after lag and saturation [N m]."""
    motor_torque_demand_nm: OutputPort[float] = output_port(float)
    """Post-fault, post-lag electromagnetic torque demand [N m]."""
    friction_torque_nm: OutputPort[float] = output_port(float)
    """Modeled bearing-friction torque opposing rotor motion [N m]."""
    momentum_fraction: OutputPort[float] = output_port(float)
    """Absolute stored momentum divided by the usable wheel limit."""
    saturated: OutputPort[bool] = output_port(bool)
    """Whether the rotor is at its speed or momentum-storage limit."""


@dataclass
class NodeReactionWheelParameters:
    """Faultable reaction-wheel health parameters."""

    torque_effectiveness: NodeParameter[float] = parameter(1.0, value_type=float)
    """Multiplicative actuator effectiveness applied to commanded torque."""
    torque_bias_nm: NodeParameter[float] = parameter(0.0, value_type=float)
    """Additive torque bias after effectiveness scaling [N m]."""
    friction_scale: NodeParameter[float] = parameter(1.0, value_type=float)
    """Multiplier on viscous and Coulomb wheel friction."""
    command_lag_scale: NodeParameter[float] = parameter(1.0, value_type=float)
    """Multiplier on motor command lag time constant."""
    locked_speed_rads: NodeParameter[float | None] = parameter(
        None, value_type=float | None
    )
    """If set, hold wheel speed at this value and suppress commanded torque."""


class NodeReactionWheel(
    NodeDifferential[
        np.ndarray,
        NodeReactionWheelInputs,
        NodeReactionWheelOutputs,
        NodeReactionWheelParameters,
        EmptySpec,
    ]
):
    """Single reaction wheel with saturation, lag, friction, and disturbances.

    Disabling a drive removes electromagnetic torque, including driver bias and
    lag, but does not remove the rotor's stored momentum or bearing friction:
    J * d(omega)/dt = -tau_friction during coast. The enable mask is an applied
    command, not fault truth; encoder speed and motor-current housekeeping can
    independently verify the resulting coast. A mechanical seizure still acts
    when the drive is off. This idealized power switch is assumed healthy.
    """

    Inputs = NodeReactionWheelInputs
    Outputs = NodeReactionWheelOutputs
    Parameters = NodeReactionWheelParameters

    def __init__(self, wheel_idx: int, cfg: Any, wheel_axis: np.ndarray, **kwargs):
        """Initialize a single reaction wheel model.

        Parameters
        ----------
        wheel_idx : int
            Index of the wheel within the tetrahedral wheel set.
        cfg : Any
            Configuration object with wheel inertia, limits, friction, lag, and jitter fields.
        wheel_axis : np.ndarray
            Wheel spin axis expressed in body coordinates.
        **kwargs
            Additional keyword arguments forwarded to ``NodeDifferential``.
        """
        self._wheel_idx = wheel_idx
        self._cfg = cfg
        self._wheel_axis = normalize(wheel_axis)
        self._j = cfg.wheel_inertia_kgm2[0]
        self._tau_max = cfg.torque_max_nm[0]
        self._omega_max = cfg.wheel_speed_max_rads[0]
        self._h_max = cfg.momentum_max_nms[0]
        super().__init__(zeros(1), **kwargs)
        self._i = self.i
        self._o = self.o

    def initialize(self):
        """Reset wheel speed, command lag, and deterministic noise state."""
        self._t = 0.0
        self._tau_cmd_lagged = as_tensor(0.0)
        self._rng = np.random.default_rng(7 + self._wheel_idx)
        initial = getattr(self._cfg, 'initial_speed_rad_s', (0.,)*4)[self._wheel_idx]
        self.reset_state(initial)

    def reset_state(self, omega_rads: float = 0.0, sim_time: float = 0.0):
        """Reset wheel angular speed and internal lag/noise state.

        Parameters
        ----------
        omega_rads : float, optional
            Initial wheel angular speed [rad/s].
        sim_time : float, optional
            Simulation time associated with the reset state [s].
        """
        self.state = as_tensor([omega_rads])
        self._t = float(sim_time)
        self._tau_cmd_lagged = as_tensor(0.0)
        self._rng = np.random.default_rng(7 + self._wheel_idx)

    def update(self, sim_time: float):
        """Advance wheel speed and write momentum and torque outputs.

        Parameters
        ----------
        sim_time : float
            Current simulation time [s].
        """
        dt = sim_time - self._t
        if dt <= 0.0:
            return

        tau_cmd = self.i.tau_cmd.read().value
        if tau_cmd is None:
            tau_cmd = zeros(1)
        tau_cmd_flat = (
            tau_cmd.reshape(-1)
            if torch.is_tensor(tau_cmd)
            else as_tensor(tau_cmd).reshape(-1)
        )
        tau_cmd_scalar = (
            tau_cmd_flat[self._wheel_idx]
            if tau_cmd_flat.numel() > 1
            else tau_cmd_flat[0]
        )
        tau_cmd_scalar = tau_cmd_scalar * as_tensor(
            self.p.torque_effectiveness.value
        ) + as_tensor(self.p.torque_bias_nm.value)
        tau_cmd_scalar = torch.clamp(tau_cmd_scalar, -self._tau_max, self._tau_max)

        lag_tau_s = self._cfg.command_lag_tau_s * as_tensor(
            self.p.command_lag_scale.value
        )
        enabled = self.i.enabled_wheels.read().value
        endpoint_torque, mean_torque = motor_lag_step(
            to_float(tau_cmd_scalar), to_float(self._tau_cmd_lagged), dt,
            to_float(lag_tau_s),
            enabled=enabled is None or bool(enabled[self._wheel_idx]),
        )
        self._tau_cmd_lagged = as_tensor(endpoint_torque)

        omega = self.state[0]
        friction_scale = as_tensor(self.p.friction_scale.value)

        locked_speed = self.p.locked_speed_rads.value
        omega_limit_from_h = self._h_max / max(self._j, 1e-9)
        omega_limit = min(self._omega_max, omega_limit_from_h)
        if locked_speed is None:
            omega_new = as_tensor(implicit_wheel_speed(
                to_float(omega), mean_torque, dt, self._j,
                self._cfg.viscous_friction_nms * to_float(friction_scale),
                self._cfg.coulomb_friction_nm * to_float(friction_scale),
            ))
            omega_new = torch.clamp(omega_new, -omega_limit, omega_limit)
        else:
            omega_new = torch.clamp(as_tensor(locked_speed), -omega_limit, omega_limit)

        # End-step friction matches the implicit mechanical update. Motor impulse
        # uses the exact lag integral; current telemetry remains endpoint torque.
        # Thermal power still uses end-step quadrature (not exact energy closure).
        tau_fric = friction_scale * (
            self._cfg.viscous_friction_nms * omega_new
            + self._cfg.coulomb_friction_nm * torch.tanh(omega_new / .01)
        )

        effective_domega = (omega_new - omega) / max(dt, 1e-9)
        # A seized rotor transfers its relative angular momentum to the bus.
        tau_rw_wheel = self._j * effective_domega
        h_rw_body = self._j * omega_new * self._wheel_axis
        # Rigid-body wheel torque has an equal rotor-momentum change.
        tau_rw_body = -tau_rw_wheel * self._wheel_axis

        self.state = omega_new.reshape(1)
        self._t = sim_time

        self.o.h_rw.write(h_rw_body, sim_time)
        self.o.tau_rw.write(tau_rw_body, sim_time)
        self.o.omega.write(omega_new.reshape(1), sim_time)
        self.o.wheel_torque.write(tau_rw_wheel, sim_time)
        self.o.motor_torque_demand_nm.write(self._tau_cmd_lagged, sim_time)
        self.o.friction_torque_nm.write(tau_fric, sim_time)
        momentum_fraction = torch.clamp(
            torch.abs(omega_new) / max(omega_limit, 1e-12), 0.0, 1.0
        )
        self.o.momentum_fraction.write(momentum_fraction, sim_time)
        self.o.saturated.write(to_float(momentum_fraction) >= 1.0 - 1e-9, sim_time)


@dataclass
class NodeWheelAggregatorInputs:
    """Input ports for four-wheel momentum and torque aggregation."""

    h_rw_0: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    """Wheel 0 angular momentum in body coordinates [N m s]."""
    h_rw_1: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    """Wheel 1 angular momentum in body coordinates [N m s]."""
    h_rw_2: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    """Wheel 2 angular momentum in body coordinates [N m s]."""
    h_rw_3: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    """Wheel 3 angular momentum in body coordinates [N m s]."""
    tau_rw_0: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    """Wheel 0 body torque [N m]."""
    tau_rw_1: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    """Wheel 1 body torque [N m]."""
    tau_rw_2: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    """Wheel 2 body torque [N m]."""
    tau_rw_3: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    """Wheel 3 body torque [N m]."""


@dataclass
class NodeWheelAggregatorOutputs:
    """Output ports for total reaction-wheel effects."""

    h_rw_total: OutputPort[np.ndarray] = output_port(
        np.ndarray, dtype=float, shape=(3,)
    )
    """Total reaction-wheel angular momentum in body coordinates [N m s]."""
    tau_rw_total: OutputPort[np.ndarray] = output_port(
        np.ndarray, dtype=float, shape=(3,)
    )
    """Total reaction-wheel body torque [N m]."""


class NodeWheelAggregator(
    Node[NodeWheelAggregatorInputs, NodeWheelAggregatorOutputs, EmptySpec, EmptySpec]
):
    """Sum momentum and torque from all four wheels."""

    Inputs = NodeWheelAggregatorInputs
    Outputs = NodeWheelAggregatorOutputs

    def __init__(self, **kwargs):
        """Initialize the wheel aggregation node.

        Parameters
        ----------
        **kwargs
            Additional keyword arguments forwarded to ``Node``.
        """
        super().__init__(**kwargs)
        self._i = self.i
        self._o = self.o

    def update(self, sim_time: float):
        """Sum wheel momentum and torque contributions.

        Parameters
        ----------
        sim_time : float
            Current simulation time [s].
        """
        h_rw = zeros(3)
        tau_rw = zeros(3)
        for idx in range(4):
            h = getattr(self.i, f"h_rw_{idx}").read().value
            tau = getattr(self.i, f"tau_rw_{idx}").read().value
            if h is not None:
                h_rw = h_rw + as_tensor(h)
            if tau is not None:
                tau_rw = tau_rw + as_tensor(tau)
        self.o.h_rw_total.write(h_rw, sim_time)
        self.o.tau_rw_total.write(tau_rw, sim_time)
