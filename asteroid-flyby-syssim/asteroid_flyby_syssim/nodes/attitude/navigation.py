"""Attitude navigation sensor and estimator nodes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch

from syssim.core import EmptySpec, InputPort, Node, OutputPort, input_port, output_port

from ..common import (
    as_tensor,
    identity_quaternion,
    normalize_quaternion_wxyz,
    quat_apply_wxyz,
    quat_conjugate_wxyz,
    quat_from_rotvec,
    quat_multiply_wxyz,
    quat_to_rotvec,
    to_float,
    zeros,
)


@dataclass
class StarTrackerConfig:
    """Configuration for a Basilisk-inspired star-tracker attitude sensor."""

    sample_period_s: float = 5.0
    """Measurement period [s], intentionally lower rate than the gyro/control loop."""
    attitude_noise_std_rad: float = 1e-4
    """White attitude measurement noise applied as a small rotation vector [rad]."""
    walk_bounds_rad: tuple[float, float, float] = (1e-3, 1e-3, 1e-3)
    """Per-axis bounds for the slowly varying attitude-error walk [rad]."""
    error_persistence: float = 0.95
    """Gauss-Markov persistence for the attitude-error walk."""
    rng_seed: Optional[int] = None
    """Optional deterministic seed for repeatable sensor noise."""


@dataclass
class NodeStarTrackerInputs:
    """Input ports for the star-tracker sensor."""

    q: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(4,))
    """True body-to-inertial attitude quaternion [w, x, y, z]."""


@dataclass
class NodeStarTrackerOutputs:
    """Output ports for the star-tracker sensor."""

    q: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(4,))
    """Measured body-to-inertial attitude quaternion [w, x, y, z]."""
    valid: OutputPort[bool] = output_port(bool)
    """Whether this output is a valid star-tracker measurement."""
    time_tag_s: OutputPort[float] = output_port(float)
    """Simulation time tag for the measurement [s]."""
    error_rotvec: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(3,))
    """Applied small-angle attitude error as a rotation vector [rad]."""


class NodeStarTracker(Node[NodeStarTrackerInputs, NodeStarTrackerOutputs, EmptySpec, StarTrackerConfig]):
    """Quaternion star-tracker sensor with bounded Gauss-Markov attitude error.

    This model follows the same high-level design as Basilisk's starTracker:
    it converts true spacecraft attitude into a quaternion/Euler-parameter
    sensor message and perturbs it with a Gauss-Markov attitude error with
    walk bounds. See the Basilisk module docs and technical memo:
    https://avslab.github.io/basilisk/Documentation/simulation/sensors/starTracker/starTracker.html
    https://avslab.github.io/basilisk/_downloads/2c95b2874982d639fa15c35fa5548ceb/Basilisk-star_tracker-20161101.pdf
    """

    Inputs = NodeStarTrackerInputs
    Outputs = NodeStarTrackerOutputs
    Config = StarTrackerConfig

    def __init__(self, config: StarTrackerConfig | None = None, name: str = "star_tracker", **kwargs):
        cfg = config or StarTrackerConfig()
        kwargs.setdefault("sample_period", cfg.sample_period_s)
        super().__init__(config=cfg, name=name, **kwargs)

    def initialize(self) -> None:
        """Reset stochastic error state and publish an invalid identity sample."""
        self._rng = np.random.default_rng(self.config.rng_seed)
        self._walk_error = zeros(3)
        self.o.q.write(identity_quaternion(), 0.0)
        self.o.valid.write(False, 0.0)
        self.o.time_tag_s.write(0.0, 0.0)
        self.o.error_rotvec.write(zeros(3), 0.0)

    def update(self, sim_time: float) -> None:
        """Generate one star-tracker quaternion measurement."""
        q_true = self.i.q.read().value
        q_true = normalize_quaternion_wxyz(
            identity_quaternion() if q_true is None else q_true
        )

        std = float(self.config.attitude_noise_std_rad)
        alpha = float(np.clip(self.config.error_persistence, 0.0, 1.0))
        bounds = as_tensor(self.config.walk_bounds_rad)
        self._walk_error = alpha * self._walk_error + as_tensor(self._rng.normal(0.0, std, size=3))
        self._walk_error = torch.clamp(self._walk_error, -bounds, bounds)
        error_rotvec = self._walk_error + as_tensor(self._rng.normal(0.0, std, size=3))

        q_meas = normalize_quaternion_wxyz(quat_multiply_wxyz(quat_from_rotvec(error_rotvec), q_true))
        if to_float(torch.dot(q_meas, q_true)) < 0.0:
            q_meas = -q_meas

        self.o.q.write(q_meas, sim_time)
        self.o.valid.write(True, sim_time)
        self.o.time_tag_s.write(float(sim_time), sim_time)
        self.o.error_rotvec.write(error_rotvec, sim_time)


@dataclass
class AttitudeEstimatorConfig:
    """Configuration for gyro/star-tracker complementary attitude estimation."""

    star_correction_gain: float = 0.6
    """Fraction of each fresh star-tracker attitude residual applied to the estimate."""
    gyro_bias_gain: float = 0.02
    """Low-rate gyro-bias correction gain from star-tracker residuals."""
    max_star_correction_rad: float = 0.05
    """Maximum star-tracker correction angle applied in one update [rad]."""
    gyro_dropout_rate_decay: float = 0.8
    """Per-step decay applied to held gyro rate while gyro samples are invalid."""
    max_rate_norm_rad_s: float = 0.2
    """Maximum propagated rate norm accepted from gyro data [rad/s]."""
    max_bias_norm_rad_s: float = 0.05
    """Maximum estimated gyro-bias norm [rad/s]."""
    star_rate_gain: float = 1.0
    """Blend applied to star-tracker finite-difference rate during gyro dropout."""


@dataclass
class NodeAttitudeEstimatorInputs:
    """Input ports for attitude estimation."""

    gyro_measurement: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    """Measured body angular velocity from the gyroscope [rad/s]."""
    star_tracker_q: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(4,))
    """Measured body-to-inertial quaternion from the star tracker [w, x, y, z]."""
    star_tracker_valid: InputPort[bool] = input_port(bool)
    """Whether the star-tracker quaternion is valid."""
    star_tracker_time_tag_s: InputPort[float] = input_port(float)
    """Star-tracker measurement time tag [s]."""


@dataclass
class NodeAttitudeEstimatorOutputs:
    """Output ports for attitude estimation."""

    q: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(4,))
    """Estimated body-to-inertial quaternion [w, x, y, z]."""
    w: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(3,))
    """Estimated body angular velocity [rad/s]."""
    gyro_bias: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(3,))
    """Estimated additive gyro bias [rad/s]."""
    star_update_used: OutputPort[bool] = output_port(bool)
    """Whether a fresh star-tracker update corrected this estimate."""
    gyro_valid: OutputPort[bool] = output_port(bool)
    """Whether the current gyro sample was finite."""
    star_correction_angle_rad: OutputPort[float] = output_port(float)
    """Magnitude of the fresh star-tracker residual applied this step [rad]."""


class NodeAttitudeEstimator(
    Node[NodeAttitudeEstimatorInputs, NodeAttitudeEstimatorOutputs, EmptySpec, AttitudeEstimatorConfig]
):
    """Complementary attitude estimator fusing gyro propagation and star updates."""

    Inputs = NodeAttitudeEstimatorInputs
    Outputs = NodeAttitudeEstimatorOutputs
    Config = AttitudeEstimatorConfig

    def initialize(self) -> None:
        """Reset estimator state and publish an identity initial estimate."""
        self._t = 0.0
        self._q_est = identity_quaternion()
        self._last_rate_meas = zeros(3)
        self._bias_est = zeros(3)
        self._last_star_time = float("-inf")
        self._last_star_q = self._q_est
        self._write_outputs(0.0, star_update_used=False, gyro_valid=True, correction_angle=0.0)

    def update(self, sim_time: float) -> None:
        """Propagate with gyro data and correct on fresh star-tracker samples."""
        dt = max(0.0, float(sim_time) - self._t)
        gyro_sample = self.i.gyro_measurement.read().value
        gyro_valid = gyro_sample is not None and bool(torch.all(torch.isfinite(as_tensor(gyro_sample))).detach().cpu())
        if gyro_valid:
            self._last_rate_meas = as_tensor(gyro_sample)
        else:
            self._last_rate_meas *= float(np.clip(self.config.gyro_dropout_rate_decay, 0.0, 1.0))
        self._last_rate_meas = self._clip_norm(self._last_rate_meas, self.config.max_rate_norm_rad_s)

        w_est = self._last_rate_meas - self._bias_est
        if dt > 0.0:
            self._q_est = normalize_quaternion_wxyz(quat_multiply_wxyz(self._q_est, quat_from_rotvec(w_est * dt)))

        correction_angle = 0.0
        star_update_used = False
        star_valid = bool(self.i.star_tracker_valid.read().value)
        star_time = self.i.star_tracker_time_tag_s.read().value
        q_star = self.i.star_tracker_q.read().value
        if star_valid and q_star is not None and star_time is not None and float(star_time) > self._last_star_time:
            q_star = normalize_quaternion_wxyz(q_star)
            residual_i = quat_to_rotvec(quat_multiply_wxyz(q_star, quat_conjugate_wxyz(self._q_est)))
            residual_angle = to_float(torch.linalg.norm(residual_i))
            if not np.isfinite(self._last_star_time):
                self._q_est = q_star
                correction_angle = residual_angle
            elif residual_angle > 0.0:
                max_angle = max(float(self.config.max_star_correction_rad), 0.0)
                if max_angle and residual_angle > max_angle:
                    residual_i = residual_i * (max_angle / residual_angle)
                    residual_angle = max_angle
                gain = float(np.clip(self.config.star_correction_gain, 0.0, 1.0))
                self._q_est = normalize_quaternion_wxyz(quat_multiply_wxyz(quat_from_rotvec(gain * residual_i), self._q_est))
                star_dt = max(float(star_time) - self._last_star_time, dt, 1e-9)
                if np.isfinite(self._last_star_time):
                    star_rate_b = quat_to_rotvec(quat_multiply_wxyz(quat_conjugate_wxyz(self._last_star_q), q_star)) / star_dt
                    rate_gain = float(np.clip(self.config.star_rate_gain, 0.0, 1.0))
                    if not gyro_valid:
                        self._last_rate_meas = (1.0 - rate_gain) * self._last_rate_meas + rate_gain * (
                            star_rate_b + self._bias_est
                        )
                        self._last_rate_meas = self._clip_norm(self._last_rate_meas, self.config.max_rate_norm_rad_s)
                    residual_b = quat_apply_wxyz(quat_conjugate_wxyz(self._q_est), residual_i)
                    self._bias_est -= float(self.config.gyro_bias_gain) * residual_b / star_dt
                    self._bias_est = self._clip_norm(self._bias_est, self.config.max_bias_norm_rad_s)
                correction_angle = residual_angle
            self._last_star_time = float(star_time)
            self._last_star_q = q_star
            star_update_used = True

        self._t = float(sim_time)
        self._write_outputs(sim_time, star_update_used=star_update_used, gyro_valid=gyro_valid, correction_angle=correction_angle)

    def _write_outputs(self, sim_time: float, *, star_update_used: bool, gyro_valid: bool, correction_angle: float) -> None:
        """Write estimator outputs."""
        self.o.q.write(self._q_est, sim_time)
        self.o.w.write(self._last_rate_meas - self._bias_est, sim_time)
        self.o.gyro_bias.write(self._bias_est, sim_time)
        self.o.star_update_used.write(bool(star_update_used), sim_time)
        self.o.gyro_valid.write(bool(gyro_valid), sim_time)
        self.o.star_correction_angle_rad.write(float(correction_angle), sim_time)

    @staticmethod
    def _clip_norm(vector, max_norm: float):
        """Clip a vector by Euclidean norm without changing finite small vectors."""
        vector = as_tensor(vector)
        norm = torch.linalg.norm(vector)
        max_norm = float(max_norm)
        if max_norm <= 0.0 or to_float(norm) <= max_norm:
            return vector
        return vector * (max_norm / torch.clamp(norm, min=1e-12))
