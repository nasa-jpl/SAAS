"""Generate paired keep/transfer experiments with a small syssim NodeSystem.

Only ``observations`` cross into inference. ``truth`` and episode parameters are
retained for plots, physical checks and outcome supervision, never as features.
The ideal fast attitude controller uses plant angle/rate; the study's noisy 1 Hz
telemetry is the only information supplied to fault protection. Motor self-heating,
sensor faults, external torques and electrical transients are deferred.
"""

from dataclasses import dataclass

import numpy as np
from syssim.core import NodeSystem

from ...faults.rwa_study import RWAStudyFault
from ...nodes.rwa.thermal_pair import NodeThermalWheelPair


FAMILIES = ("thermal_damage", "thermal_recovered", "local_friction", "nominal")
# All channels have an observable definition; no fault metadata enters this list.
CHANNELS = ("primary_speed", "backup_speed", "primary_current", "backup_current",
            "primary_housing", "backup_housing", "angle", "body_rate", "reference",
            "command_primary", "command_backup", "mean_primary_speed", "mean_primary_current")


@dataclass(frozen=True)
class StudyConfig:
    """Reproducible physical design; temperatures in C and mechanics in SI units."""

    friction_regime: str = "persistent"
    task_amplitude: float = .15
    dt: float = .1
    duration: float = 180.
    decision: float = 120.
    transfer_delay: float = .5
    settle_time: float = 10.
    tracking_limit_deg: float = 1.
    hard_error_deg: float = 10.
    speed_limit: float = 120.
    train_episodes: int = 256
    validation_episodes: int = 128
    test_episodes: int = 128
    stress_episodes: int = 64
    training_seeds: tuple = (0, 1, 2)
    updates: int = 300
    training_seconds: float = 60.

    def __post_init__(self):
        """Reject clocks that cannot preserve exact 1 Hz and action boundaries."""
        if self.dt <= 0 or any(abs(x / self.dt - round(x / self.dt)) > 1.e-8
                              for x in (1., self.duration, self.decision, self.transfer_delay)):
            raise ValueError("dt must divide telemetry, horizon, decision and transfer times")
        if not 80. <= self.decision < self.duration - self.settle_time:
            raise ValueError("The quiet prefix and complete settling horizon must exist")
        if self.friction_regime not in ("persistent", "speed_activated"):
            raise ValueError("Unknown damage-to-friction regime")


@dataclass
class EpisodeParameters:
    """Simulator-only episode draws; candidate actions share every parameter."""

    family: np.ndarray
    ambient: np.ndarray
    bearing_lag: np.ndarray
    housing_lag: np.ndarray
    friction_scale: np.ndarray
    demand_scale: np.ndarray
    heat_start: np.ndarray
    heat_duration: np.ndarray
    heat_amplitude: np.ndarray
    friction_start: np.ndarray
    extra_friction: np.ndarray
    starvation_speed: np.ndarray


@dataclass
class SimulationBatch:
    """Paired trajectories: arrays use episode, time, action, channel axes."""

    time: np.ndarray
    observations: np.ndarray
    truth: np.ndarray
    parameters: EpisodeParameters
    success: np.ndarray
    metrics: dict
    config: StudyConfig

    def prefix(self):
        """Return one completed noisy history per episode, including decision time."""
        return self.observations[:, self.time <= self.config.decision, 0].copy()


def sample_parameters(n, seed, *, stress=None, fixed=False):
    """Draw balanced independent episodes, with explicitly separate stress ranges."""
    if n < 1 or stress not in (None, "bearing_lag", "double_pulse"):
        raise ValueError("Need positive episode count and a known stress distribution")
    rng = np.random.default_rng(seed)
    family = np.arange(n) % 4
    starts = np.zeros((n, 2))
    durations = np.zeros((n, 2))
    amplitude = np.zeros((n, 2))
    starts[:, 0] = 20. if fixed else rng.uniform(16., 24., n)
    durations[:, 0] = np.where(family == 0, 40., 8.)
    if not fixed:
        durations[:, 0] *= rng.uniform(.85, 1.15, n)
    amplitude[:, 0] = np.where(family < 2, 40., 0.)
    if not fixed:
        amplitude[:, 0] *= rng.uniform(.9, 1.1, n)
    if stress == "double_pulse":
        durations[:, 0] *= .5
        starts[:, 1] = starts[:, 0] + durations[:, 0] + 8.
        durations[:, 1] = durations[:, 0]
        amplitude[:, 1] = amplitude[:, 0]
    return EpisodeParameters(
        family=family, ambient=np.full(n, 20.) if fixed else rng.uniform(19., 21., n),
        bearing_lag=(rng.uniform(18., 24., n) if stress == "bearing_lag" else
                     np.full(n, 12.) if fixed else rng.uniform(9., 15., n)),
        housing_lag=np.full(n, 8.) if fixed else rng.uniform(7.5, 8.5, n),
        friction_scale=np.ones(n) if fixed else rng.uniform(.8, 1.2, n),
        demand_scale=np.ones(n) if fixed else rng.uniform(.9, 1.1, n),
        heat_start=starts, heat_duration=durations, heat_amplitude=amplitude,
        friction_start=np.full(n, 35.) if fixed else rng.uniform(30., 40., n),
        extra_friction=np.where(family == 2, .002 if fixed else rng.uniform(.0015, .0025, n), 0.),
        starvation_speed=np.full(n, 55.) if fixed else rng.uniform(50., 60., n))


def reference(time, decision=120., task_amplitude=.15):
    """Return a smooth exercise/quiet/task angle, rate and acceleration reference."""
    if 80. <= time < decision:
        return np.zeros(3)
    amplitude = .08 if time < 80. else task_amplitude
    phase = time if time < 80. else time - decision
    frequency = 2. * np.pi / 20.
    return amplitude * np.array([1. - np.cos(frequency * phase),
                                 frequency * np.sin(frequency * phase),
                                 frequency ** 2 * np.cos(frequency * phase)])


def simulate_batch(n=4, seed=0, *, config=None, stress=None, fixed=False, noise=True,
                   parameters=None):
    """Simulate both actions together with identical initial state and sensor noise.

    Commands at t drive (t,t+dt]; the first branch difference is after the decision.
    Sensor samples are instantaneous except the explicitly named interval means,
    which summarize (t-1,t]. Their first sample is unavailable, represented by NaN.
    """
    from .logic import task_success

    cfg = config or StudyConfig()
    p = parameters or sample_parameters(n, seed, stress=stress, fixed=fixed)
    n = len(p.family)
    system = NodeSystem()
    plant = system.add_node(NodeThermalWheelPair(
        (n, 2), name="wheel_pair", ambient=p.ambient[:, None],
        bearing_lag=p.bearing_lag[:, None], housing_lag=p.housing_lag[:, None],
        friction_scale=p.friction_scale[:, None],
        starvation_speed=p.starvation_speed[:, None] if cfg.friction_regime == "speed_activated" else None))
    system.add_faults([
        RWAStudyFault(plant.p.heat, starts=p.heat_start, durations=p.heat_duration,
                      amplitudes=p.heat_amplitude, dt=cfg.dt, name="thermal_pulses"),
        RWAStudyFault(plant.p.friction, starts=p.friction_start[:, None],
                      durations=np.full((n, 1), cfg.duration), amplitudes=p.extra_friction[:, None],
                      dt=cfg.dt, name="local_drag")])
    system.initialize(cfg.dt)
    count = round(cfg.duration / cfg.dt)
    stride = round(1. / cfg.dt)
    times = np.arange(round(cfg.duration) + 1, dtype=float)
    truth = np.zeros((n, len(times), 2, 10))
    obs = np.zeros((n, len(times), 2, len(CHANNELS)))
    truth[:, 0] = plant.state
    obs[:, 0, :, 4:6] = plant.state[..., 4:6]
    obs[:, 0, :, 11:13] = np.nan
    speed_sum = np.zeros((n, 2))
    current_sum = np.zeros((n, 2))
    # High-rate outcomes include the complete trace, not only downsampled telemetry.
    errors, speeds, torques = [], [], []
    post_times = []
    for k in range(count):
        left = round(k * cfg.dt, 10)
        ref = reference(left, cfg.decision, cfg.task_amplitude)[:, None] * p.demand_scale[None, :]
        demand = (5. * ref[2, :, None] - (plant.state[..., 0] - ref[0, :, None])
                  - 4. * (plant.state[..., 1] - ref[1, :, None]))
        torque = np.zeros((n, 2, 2))
        torque[..., 0] = np.clip(-demand, -.12, .12)
        if left >= cfg.decision:
            torque[:, 1, 0] = 0.
            if left >= cfg.decision + cfg.transfer_delay:
                torque[:, 1, 1] = np.clip(-demand[:, 1], -.12, .12)
        speed_before = plant.wheel_speed().copy()
        plant.i.torque.write(torque, left)
        system.step()
        speed = plant.wheel_speed()
        speed_sum += .5 * (speed_before[..., 0] + speed[..., 0])
        current_sum += torque[..., 0] / plant.torque_constant
        end = round((k + 1) * cfg.dt, 10)
        ref_end = reference(end, cfg.decision, cfg.task_amplitude)[0] * p.demand_scale
        if end >= cfg.decision:
            post_times.append(end)
            errors.append(np.abs(plant.state[..., 0] - ref_end[:, None]))
            speeds.append(np.max(np.abs(speed), axis=-1))
            torques.append(np.max(np.abs(torque), axis=-1))
        if (k + 1) % stride == 0:
            j = (k + 1) // stride
            truth[:, j] = plant.state
            obs[:, j, :, :2] = speed
            obs[:, j, :, 2:4] = torque / plant.torque_constant
            obs[:, j, :, 4:6] = plant.state[..., 4:6]
            obs[:, j, :, 6:8] = plant.state[..., :2]
            obs[:, j, :, 8] = ref_end[:, None]
            obs[:, j, :, 9:11] = torque
            obs[:, j, :, 11] = speed_sum / stride
            obs[:, j, :, 12] = current_sum / stride
            speed_sum.fill(0.)
            current_sum.fill(0.)
    system.finalize()
    if noise:
        # Separate episode streams make B=1 and batched runs reproducibly equivalent.
        sigma = np.array([.05, .05, .02, .02, .1, .1, np.deg2rad(.02),
                          np.deg2rad(.01), 0., 0., 0., .05 / np.sqrt(stride), .02 / np.sqrt(stride)])
        for i in range(n):
            rng = np.random.default_rng(np.random.SeedSequence([seed, i, 739]))
            obs[i] += rng.normal(size=(len(times), 1, len(CHANNELS))) * sigma
    errors = np.stack(errors, axis=1)
    speeds = np.stack(speeds, axis=1)
    torques = np.stack(torques, axis=1)
    success = task_success(np.array(post_times), errors, speeds, cfg)
    metrics = {"error_integral_deg_s": np.rad2deg(np.trapezoid(errors, post_times, axis=1)),
               "peak_error_deg": np.rad2deg(errors.max(axis=1)),
               "speed_margin_rad_s": cfg.speed_limit - speeds.max(axis=1),
               "torque_margin_nm": .12 - torques.max(axis=1)}
    return SimulationBatch(times, obs, truth, p, success, metrics, cfg)
