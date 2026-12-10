"""Delayed ground-navigation measurement emulation for coarse onboard pointing."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from syssim.core import EmptySpec, InputPort, Node, OutputPort, input_port, output_port

from ..common import to_numpy


@dataclass(frozen=True)
class GroundNavigationEstimate:
    """Delayed asteroid-relative state available to onboard guidance."""

    time: float
    epoch_s: float
    position_m: tuple[float, float, float]
    velocity_mps: tuple[float, float, float]
    covariance: tuple[float, ...]
    valid: bool

    @property
    def age_s(self) -> float:
        return max(0.0, self.time - self.epoch_s)


@dataclass
class GroundNavigationConfig:
    """Deep-space ground-solution cadence, uncertainty, and delivery delay."""

    tracking_period_s: float = 6.0 * 3600.0
    processing_delay_s: float = 3600.0
    earth_range_au: float = 2.0
    cross_track_sigma_deg: float = 5.0
    radial_sigma_fraction: float = 0.05
    velocity_sigma_mps: float = 0.05
    max_age_s: float = 12.0 * 3600.0
    rng_seed: int = 19


@dataclass
class NodeGroundNavigationInputs:
    truth_position: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(3,)
    )
    truth_velocity: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(3,)
    )


@dataclass
class NodeGroundNavigationOutputs:
    estimate: OutputPort[GroundNavigationEstimate] = output_port(
        GroundNavigationEstimate
    )
    position: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(3,))
    velocity: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(3,))
    valid: OutputPort[bool] = output_port(bool)
    age_s: OutputPort[float] = output_port(float)


class NodeGroundNavigation(
    Node[
        NodeGroundNavigationInputs,
        NodeGroundNavigationOutputs,
        EmptySpec,
        GroundNavigationConfig,
    ]
):
    """Generate noisy ground states, delay delivery, and propagate onboard.

    Simulator truth is used only inside this measurement-emulation node.  The
    guidance and FDIR consumers see the timestamped estimate and covariance,
    matching the research boundary used for flight-like telemetry.
    """

    Inputs = NodeGroundNavigationInputs
    Outputs = NodeGroundNavigationOutputs
    Config = GroundNavigationConfig
    AU_M = 149_597_870_700.0
    LIGHT_SPEED_MPS = 299_792_458.0

    def __init__(
        self, mu: float, config: GroundNavigationConfig | None = None, **kwargs
    ):
        self._mu = float(mu)
        super().__init__(config=config, **kwargs)

    def initialize(self) -> None:
        self._rng = np.random.default_rng(self.config.rng_seed)
        self._next_track_s = 0.0
        self._pending: list[tuple[float, float, np.ndarray, np.ndarray]] = []
        self._delivered: tuple[float, np.ndarray, np.ndarray] | None = None

    def update(self, sim_time: float) -> None:
        position = self.i.truth_position.read().value
        velocity = self.i.truth_velocity.read().value
        if position is None or velocity is None:
            return
        position = to_numpy(position).reshape(3)
        velocity = to_numpy(velocity).reshape(3)

        if sim_time + 1e-9 >= self._next_track_s:
            state, covariance = self._measure(position, velocity)
            # The initial estimate is preloaded before the simulated encounter;
            # later solutions incur processing plus one-way light time.
            delay = 0.0 if self._delivered is None else self._delivery_delay_s()
            self._pending.append((sim_time + delay, float(sim_time), state, covariance))
            self._next_track_s = float(sim_time) + max(
                self.config.tracking_period_s, 1e-9
            )

        delivered = [item for item in self._pending if item[0] <= sim_time + 1e-9]
        if delivered:
            _, epoch, state, covariance = delivered[-1]
            self._delivered = (epoch, state, covariance)
            self._pending = [
                item for item in self._pending if item[0] > sim_time + 1e-9
            ]
        if self._delivered is None:
            return

        epoch, state, covariance = self._delivered
        dt = max(0.0, float(sim_time) - epoch)
        propagated = self._propagate(state, dt)
        covariance = self._propagate_covariance(covariance, dt)
        valid = bool(np.all(np.isfinite(propagated)) and dt <= self.config.max_age_s)
        estimate = GroundNavigationEstimate(
            time=float(sim_time),
            epoch_s=epoch,
            position_m=tuple(float(x) for x in propagated[:3]),
            velocity_mps=tuple(float(x) for x in propagated[3:]),
            covariance=tuple(float(x) for x in covariance.reshape(-1)),
            valid=valid,
        )
        self.o.estimate.write(estimate, sim_time)
        self.o.position.write(propagated[:3], sim_time)
        self.o.velocity.write(propagated[3:], sim_time)
        self.o.valid.write(valid, sim_time)
        self.o.age_s.write(dt, sim_time)

    def _delivery_delay_s(self) -> float:
        return (
            self.config.processing_delay_s
            + self.config.earth_range_au * self.AU_M / self.LIGHT_SPEED_MPS
        )

    def _measure(
        self, position: np.ndarray, velocity: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        radius = max(float(np.linalg.norm(position)), 1.0)
        radial = position / radius
        reference = np.array([0.0, 0.0, 1.0])
        if abs(float(np.dot(radial, reference))) > 0.95:
            reference = np.array([0.0, 1.0, 0.0])
        cross_1 = np.cross(radial, reference)
        cross_1 /= np.linalg.norm(cross_1)
        cross_2 = np.cross(radial, cross_1)
        sigma_r = self.config.radial_sigma_fraction * radius
        sigma_cross = radius * np.tan(np.deg2rad(self.config.cross_track_sigma_deg))
        position_error = (
            self._rng.normal(0.0, sigma_r) * radial
            + self._rng.normal(0.0, sigma_cross) * cross_1
            + self._rng.normal(0.0, sigma_cross) * cross_2
        )
        velocity_error = self._rng.normal(0.0, self.config.velocity_sigma_mps, size=3)
        basis = np.column_stack((radial, cross_1, cross_2))
        position_covariance = (
            basis @ np.diag([sigma_r**2, sigma_cross**2, sigma_cross**2]) @ basis.T
        )
        covariance = np.zeros((6, 6), dtype=float)
        covariance[:3, :3] = position_covariance
        covariance[3:, 3:] = np.eye(3) * self.config.velocity_sigma_mps**2
        return np.r_[position + position_error, velocity + velocity_error], covariance

    def _propagate(self, state: np.ndarray, duration_s: float) -> np.ndarray:
        result = state.copy()
        remaining = float(duration_s)
        while remaining > 1e-9:
            dt = min(60.0, remaining)
            r, v = result[:3], result[3:]
            acceleration = -self._mu * r / max(float(np.linalg.norm(r)) ** 3, 1.0)
            result[:3] = r + v * dt + 0.5 * acceleration * dt**2
            result[3:] = v + acceleration * dt
            remaining -= dt
        return result

    @staticmethod
    def _propagate_covariance(covariance: np.ndarray, duration_s: float) -> np.ndarray:
        transition = np.eye(6)
        transition[:3, 3:] = np.eye(3) * duration_s
        return transition @ covariance @ transition.T
