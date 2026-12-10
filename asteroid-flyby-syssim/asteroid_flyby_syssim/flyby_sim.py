"""Compose the physical flyby, measured navigation and nominal command sequence."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import torch
from syssim.core import NodeSystem

from .faults.scenarios import FaultScenarioParameters, apply_fault_scenario
from .nodes.attitude.dynamics import NodeAttitudeDynamics
from .nodes.common import TETRAHEDRAL_WHEEL_AXES, set_torch_runtime
from .nodes.attitude.control import NodeAttitudeController
from .nodes.environment.gravity import NodeAsteroidGravity
from .nodes.environment.ground_navigation import GroundNavigationConfig, NodeGroundNavigation
from .nodes.attitude.guidance import (
    NodeCenterPointingGuidance,
    NodeLookVector,
)
from .nodes.attitude.gyroscope import GyroscopeConfig, NodeGyroscope
from .nodes.mission.mission_phase import (
    MissionPhaseConfig,
    NodeMissionContext,
    NodeMissionPhase,
)
from .nodes.attitude.pointing import (
    NodePointingRouter,
)
from .nodes.attitude.navigation import (
    AttitudeEstimatorConfig,
    NodeAttitudeEstimator,
    NodeStarTracker,
    StarTrackerConfig,
)
from .nodes.mission.nominal_sequence import NodeNominalSequence, NominalSequenceConfig
from .nodes.visualization.recording import (
    NodeDataRecorder,
    NodeFrameCollector,
    NodeTrajectoryAnimator,
)
from .nodes.resources.power_thermal import (
    EPSTelemetryConfig,
    NodeEPSAcquisition,
    NodeEPSTelemetry,
    NodeWheelElectroThermal,
    NodeWheelHousekeepingSensor,
    WheelElectroThermalConfig,
    WheelHousekeepingConfig,
)
from .nodes.rwa.reaction_wheel import (
    ReactionWheelConfig,
    NodeReactionWheel,
    NodeTorqueAllocator,
    NodeWheelAggregator,
)
from .nodes.resources.safe_mode import (
    NodeCoarseSunSensor,
    NodeSunEnvironment,
    NodeSunSafeGuidance,
    NodeSurvivalResources,
    SafeModeSupportConfig,
)
from .nodes.mission.science import NodeOpticalScience, ScienceReturnConfig
from .nodes.imaging.camera import CameraConfig, NodeAsteroidCamera
from .nodes.imaging.opnav import OpNavConfig, NodeClassicalOpNav, NodeOpticalPointing
from .nodes.environment.translational import NodeHyperbolicDynamics
from .nodes.rwa.wheel_encoder import (
    NodeWheelEncoder,
    NodeWheelMomentumEstimator,
    WheelEncoderConfig,
)
from .util import write_run_outputs


def _normalize(vector: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(vector))
    return np.zeros_like(vector) if norm <= 1e-12 else vector / norm


def _hyperbolic_state_from_params(
    mu: float,
    periapsis_radius_m: float,
    external_angle: float,
    true_anomaly_deg: float,
    inbound_ra_deg: float,
    inbound_dec_deg: float,
    bplane_angle_deg: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Construct an asteroid-centered hyperbolic state from flyby geometry."""
    eccentricity = -1.0 / np.cos(np.deg2rad(external_angle))
    semilatus_rectum = periapsis_radius_m * (1.0 + eccentricity)
    anomaly = np.deg2rad(true_anomaly_deg)
    ra, dec = np.deg2rad((inbound_ra_deg, inbound_dec_deg))
    asymptote = _normalize(
        np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])
    )
    reference = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(reference, asymptote))) > 0.95:
        reference = np.array([1.0, 0.0, 0.0])
    b1 = _normalize(np.cross(asymptote, reference))
    b2 = _normalize(np.cross(asymptote, b1))
    theta = np.deg2rad(bplane_angle_deg)
    b_hat = _normalize(np.cos(theta) * b1 + np.sin(theta) * b2)
    h_hat = _normalize(np.cross(asymptote, b_hat))
    e_hat = _normalize(np.cross(h_hat, asymptote))
    p_hat = _normalize(np.cross(h_hat, e_hat))
    radius = semilatus_rectum / (1.0 + eccentricity * np.cos(anomaly))
    position = radius * (np.cos(anomaly) * e_hat + np.sin(anomaly) * p_hat)
    velocity = np.sqrt(mu / semilatus_rectum) * (
        -np.sin(anomaly) * e_hat + (eccentricity + np.cos(anomaly)) * p_hat
    )
    return position, velocity


def _sample_uniform(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    low, high = sorted(bounds)
    return float(rng.uniform(low, high))


def _wrap_deg_180(value: float) -> float:
    return (float(value) + 180.0) % 360.0 - 180.0


def _effective_flyby_config(flyby: FlybyConfig) -> FlybyConfig:
    """Return a deterministic default or a repeatably randomized flyby."""
    if not flyby.randomize_initial_conditions:
        return flyby
    rng = np.random.default_rng(flyby.random_seed)
    return replace(
        flyby,
        periapsis_radius_m=max(
            100.0,
            flyby.periapsis_radius_m
            * _sample_uniform(rng, flyby.periapsis_radius_scale_range),
        ),
        external_angle_deg=float(
            np.clip(
                flyby.external_angle_deg
                + _sample_uniform(rng, flyby.external_angle_offset_deg_range),
                95.0,
                175.0,
            )
        ),
        true_anomaly0_deg=float(
            np.clip(
                flyby.true_anomaly0_deg
                + _sample_uniform(rng, flyby.true_anomaly0_offset_deg_range),
                -170.0,
                170.0,
            )
        ),
        inbound_ra_deg=_wrap_deg_180(
            flyby.inbound_ra_deg
            + _sample_uniform(rng, flyby.inbound_ra_offset_deg_range)
        ),
        inbound_dec_deg=float(
            np.clip(
                flyby.inbound_dec_deg
                + _sample_uniform(rng, flyby.inbound_dec_offset_deg_range),
                -85.0,
                85.0,
            )
        ),
        bplane_angle_deg=_wrap_deg_180(
            flyby.bplane_angle_deg
            + _sample_uniform(rng, flyby.bplane_angle_offset_deg_range)
        ),
    )


@dataclass
class SimulationConfig:
    duration_s: float = 36_000.0
    dt_s: float = 0.5
    start_date_utc: str = "2028-01-01T00:00:00+00:00"


@dataclass
class AsteroidConfig:
    asteroid: str = "Ceres"
    gravity_lmax: int | None = 12


@dataclass
class TorchRuntimeConfig:
    device: str = "cpu"
    dtype: str = "float64"


@dataclass
class FlybyConfig:
    periapsis_radius_m: float = 8.0e5
    minimum_altitude_m: float = 1.0e5
    external_angle_deg: float = 140.0
    true_anomaly0_deg: float = -90.0
    inbound_ra_deg: float = 10.0
    inbound_dec_deg: float = 10.0
    bplane_angle_deg: float = 1.0
    randomize_initial_conditions: bool = False
    random_seed: int = 1
    periapsis_radius_scale_range: tuple[float, float] = (0.8, 1.2)
    external_angle_offset_deg_range: tuple[float, float] = (-20.0, 20.0)
    true_anomaly0_offset_deg_range: tuple[float, float] = (-45.0, 45.0)
    inbound_ra_offset_deg_range: tuple[float, float] = (-30.0, 30.0)
    inbound_dec_offset_deg_range: tuple[float, float] = (-20.0, 20.0)
    bplane_angle_offset_deg_range: tuple[float, float] = (-30.0, 30.0)


@dataclass
class SpacecraftConfig:
    inertia_kgm2: tuple[float, float, float] = (70.0, 60.0, 45.0)
    boresight_body: tuple[float, float, float] = (1.0, 0.0, 0.0)


@dataclass
class ControllerConfig:
    kp: float = 0.037
    kd: float = 1.2
    ki: float = 0.0
    integral_limit: float = 0.2


@dataclass
class NavigationConfig:
    gyroscope: GyroscopeConfig = field(
        default_factory=lambda: GyroscopeConfig(rng_seed=23)
    )
    star_tracker: StarTrackerConfig = field(
        default_factory=lambda: StarTrackerConfig(rng_seed=29)
    )
    estimator: AttitudeEstimatorConfig = field(default_factory=AttitudeEstimatorConfig)


@dataclass
class OutputConfig:
    output_dir: str = "/mnt/data1/saas-workdir/reports"
    run_name: str = "asteroid_flyby_baseline"
    record_diagnostics: bool = True
    trajectory_animation: bool = False
    trajectory_fps: float = 20.0
    render_video: bool = False
    render_fps: float = 1.0 / 500.0
    camera_width: int = 512
    camera_height: int = 512
    camera_fov_deg: float = 42.0
    spp: int = 32


@dataclass
class FlybyRunConfig:
    sim: SimulationConfig = field(default_factory=SimulationConfig)
    asteroid: AsteroidConfig = field(default_factory=AsteroidConfig)
    torch: TorchRuntimeConfig = field(default_factory=TorchRuntimeConfig)
    flyby: FlybyConfig = field(default_factory=FlybyConfig)
    spacecraft: SpacecraftConfig = field(default_factory=SpacecraftConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    navigation: NavigationConfig = field(default_factory=NavigationConfig)
    optical: CameraConfig = field(default_factory=CameraConfig)
    opnav: OpNavConfig = field(default_factory=OpNavConfig)
    ground_navigation: GroundNavigationConfig = field(
        default_factory=GroundNavigationConfig
    )
    rwa: ReactionWheelConfig = field(default_factory=ReactionWheelConfig)
    wheel_encoder: WheelEncoderConfig = field(default_factory=WheelEncoderConfig)
    wheel_electrothermal: WheelElectroThermalConfig = field(
        default_factory=WheelElectroThermalConfig
    )
    wheel_housekeeping: WheelHousekeepingConfig = field(
        default_factory=WheelHousekeepingConfig
    )
    eps_telemetry: EPSTelemetryConfig = field(default_factory=EPSTelemetryConfig)
    phases: MissionPhaseConfig = field(default_factory=MissionPhaseConfig)
    nominal_sequence: NominalSequenceConfig = field(default_factory=NominalSequenceConfig)
    science: ScienceReturnConfig = field(default_factory=ScienceReturnConfig)
    safe_mode: SafeModeSupportConfig = field(default_factory=SafeModeSupportConfig)
    output: OutputConfig = field(default_factory=OutputConfig)


@dataclass
class FlybyArtifacts:
    output_dir: Path
    trajectory_animation: Path | None
    log_csv: Path
    log_npz: Path
    rendered_video: Path | None


def _build_camera_node(cfg: FlybyRunConfig):
    """Construct an optional video camera using the same imaging implementation."""
    camera_config = replace(cfg.optical, width=cfg.output.camera_width,
                            height=cfg.output.camera_height, fov_deg=cfg.output.camera_fov_deg,
                            spp=cfg.output.spp, sample_period_s=1/max(cfg.output.render_fps, 1e-6))
    return NodeAsteroidCamera(asteroid=cfg.asteroid.asteroid, config=camera_config, name="camera")


def _connect_wheels(wheels, allocator, aggregator) -> None:
    for index, wheel in enumerate(wheels):
        allocator.o.tau_cmd_wheel >> wheel.i.tau_cmd
        allocator.o.enabled_wheels_applied >> wheel.i.enabled_wheels
        wheel.o.h_rw >> getattr(aggregator.i, f"h_rw_{index}")
        wheel.o.tau_rw >> getattr(aggregator.i, f"tau_rw_{index}")


def build_flyby_system(cfg: FlybyRunConfig) -> tuple[NodeSystem, FlybyArtifacts]:
    """Build the optical loop using Mitsuba measurements and an optional video."""
    set_torch_runtime(device=cfg.torch.device, dtype=cfg.torch.dtype)
    output_dir = Path(cfg.output.output_dir) / cfg.output.run_name
    log_prefix = output_dir / "timeseries"
    gravity = NodeAsteroidGravity(
        asteroid=cfg.asteroid.asteroid,
        lmax=cfg.asteroid.gravity_lmax,
        name="gravity",
    )
    mu = float(gravity._gravity_model.gm)
    asteroid_radius_m = float(gravity._gravity_model.r0)
    flyby = _effective_flyby_config(cfg.flyby)
    if flyby.periapsis_radius_m < asteroid_radius_m + flyby.minimum_altitude_m:
        raise ValueError(
            "Flyby periapsis violates the configured minimum surface altitude: "
            f"{flyby.periapsis_radius_m - asteroid_radius_m:.0f} m < "
            f"{flyby.minimum_altitude_m:.0f} m"
        )
    position, velocity = _hyperbolic_state_from_params(
        mu,
        flyby.periapsis_radius_m,
        flyby.external_angle_deg,
        flyby.true_anomaly0_deg,
        flyby.inbound_ra_deg,
        flyby.inbound_dec_deg,
        flyby.bplane_angle_deg,
    )

    translational = NodeHyperbolicDynamics(
        np.r_[position, velocity], mu=mu, name="translational"
    )
    mission_phase = NodeMissionPhase(mu=mu, config=cfg.phases, name="mission_phase")
    mission_context = NodeMissionContext(mu=mu, config=cfg.phases, name="mission_context")
    nominal_sequence = NodeNominalSequence(
        config=cfg.nominal_sequence,
        phase_config=cfg.phases,
        resource_config=cfg.safe_mode.survival_resources,
        wheel_config=cfg.rwa, thermal_config=cfg.wheel_electrothermal,
        name="nominal_sequence",
    )
    ground_navigation = NodeGroundNavigation(
        mu=mu, config=cfg.ground_navigation, name="ground_navigation"
    )
    coarse_guidance = NodeCenterPointingGuidance(name="coarse_guidance")
    fine_guidance = NodeOpticalPointing(config=cfg.opnav, name="coarse_fine_guidance")

    sun_config = replace(
        cfg.safe_mode.sun_environment, occulting_radius_m=asteroid_radius_m
    )
    sun_environment = NodeSunEnvironment(config=sun_config, name="sun_environment")
    coarse_sun_sensor = NodeCoarseSunSensor(
        config=cfg.safe_mode.coarse_sun_sensor, name="coarse_sun_sensor"
    )
    survival_resources = NodeSurvivalResources(
        config=cfg.safe_mode.survival_resources, name="survival_resources"
    )
    sun_safe_guidance = NodeSunSafeGuidance(
        config=cfg.safe_mode.sun_safe_guidance, name="sun_safe_guidance"
    )

    controller = NodeAttitudeController(
        kp=cfg.controller.kp,
        kd=cfg.controller.kd,
        ki=cfg.controller.ki,
        integral_limit=cfg.controller.integral_limit,
        inertia_kgm2=cfg.spacecraft.inertia_kgm2,
        name="controller",
    )
    allocator = NodeTorqueAllocator(
        enabled_wheels=cfg.rwa.enabled_wheels,
        wheel_inertia_kgm2=cfg.rwa.wheel_inertia_kgm2[0],
        torque_max_nm=cfg.rwa.torque_max_nm[0],
        momentum_balance_gain_s_inv=cfg.rwa.momentum_balance_gain_s_inv,
        nominal_speed_bias_rad_s=cfg.rwa.nominal_speed_bias_rad_s,
        name="allocator",
    )
    wheels = [
        NodeReactionWheel(
            index, cfg.rwa, TETRAHEDRAL_WHEEL_AXES[index], name=f"wheel_{index}"
        )
        for index in range(4)
    ]
    encoders = [
        NodeWheelEncoder(index, cfg.wheel_encoder, name=f"wheel_encoder_{index}")
        for index in range(4)
    ]
    wheel_electrothermal = [
        NodeWheelElectroThermal(
            index,
            cfg.wheel_electrothermal,
            name=f"wheel_electrothermal_{index}",
        )
        for index in range(4)
    ]
    wheel_housekeeping = [
        NodeWheelHousekeepingSensor(
            index,
            cfg.wheel_housekeeping,
            name=f"wheel_housekeeping_{index}",
        )
        for index in range(4)
    ]
    eps_telemetry = NodeEPSTelemetry(config=cfg.eps_telemetry, name="eps_telemetry")
    eps_acquisition = NodeEPSAcquisition(config=cfg.eps_telemetry, name="eps_acquisition")
    wheel_momentum_estimator = NodeWheelMomentumEstimator(
        cfg.rwa.wheel_inertia_kgm2[0], name="wheel_momentum_estimator"
    )
    aggregator = NodeWheelAggregator(name="aggregator")
    attitude = NodeAttitudeDynamics(
        inertia_kgm2=cfg.spacecraft.inertia_kgm2,
        x0=np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
        name="attitude",
    )
    gyroscope = NodeGyroscope(config=cfg.navigation.gyroscope, name="gyroscope")
    star_tracker = NodeStarTracker(
        config=cfg.navigation.star_tracker, name="star_tracker"
    )
    estimator = NodeAttitudeEstimator(
        config=cfg.navigation.estimator, name="attitude_estimator"
    )
    # Onboard consumers receive instrument calibration, not the selected hidden
    # shape asset, body spin or initial orientation used to generate images.
    onboard_optical = cfg.optical.calibration()
    router = NodePointingRouter(maximum_slew_rate_deg_s=cfg.nominal_sequence.maximum_slew_rate_deg_s,
                               name="pointing_router")
    look = NodeLookVector(cfg.spacecraft.boresight_body, name="look")
    science = NodeOpticalScience(config=cfg.science, sample_period_s=cfg.optical.sample_period_s,
                                 name="science_return")
    recorder = NodeDataRecorder(
        output_prefix=log_prefix,
        enabled=cfg.output.record_diagnostics,
        soc_redline=cfg.safe_mode.survival_resources.minimum_survival_soc,
        wheel_temperature_redline_c=cfg.wheel_electrothermal.maximum_temperature_c,
        name="recorder",
    )

    system = NodeSystem()
    nodes = [
        gravity,
        translational,
        mission_phase,
        ground_navigation,
        mission_context,
        nominal_sequence,
        coarse_guidance,
        sun_environment,
        coarse_sun_sensor,
        survival_resources,
        sun_safe_guidance,
        fine_guidance,
        router,
        controller,
        allocator,
        *wheels,
        *encoders,
        *wheel_electrothermal,
        *wheel_housekeeping,
        wheel_momentum_estimator,
        aggregator,
        attitude,
        gyroscope,
        star_tracker,
        estimator,
        eps_telemetry,
        eps_acquisition,
        look,
        science,
        recorder,
    ]
    for node in nodes:
        system.add_node(node)

    optical_camera = NodeAsteroidCamera(asteroid=cfg.asteroid.asteroid, config=cfg.optical,
                                        name="optical_camera")
    opnav = NodeClassicalOpNav(sensor_config=onboard_optical, config=cfg.opnav, name="opnav")
    system.add_node(optical_camera)
    system.add_node(opnav)
    translational.o.position >> optical_camera.i.position
    translational.o.velocity >> optical_camera.i.velocity
    attitude.o.q >> optical_camera.i.q
    attitude.o.w >> optical_camera.i.w
    sun_environment.o.sun_direction_i >> optical_camera.i.sun_direction_i
    optical_camera.o.frame >> opnav.i.frame
    estimator.o.q >> opnav.i.q_est
    estimator.o.w >> opnav.i.w_est
    sun_environment.o.sun_direction_i >> opnav.i.sun_direction_i
    ground_navigation.o.position >> opnav.i.coarse_position
    ground_navigation.o.velocity >> opnav.i.coarse_velocity
    opnav.o.estimate >> fine_guidance.i.estimate
    optical_camera.o.truth >> science.i.truth

    translational.o.position >> gravity.i.position
    gravity.o.gravity_accel >> translational.i.gravity_accel
    translational.o.position >> mission_phase.i.position
    translational.o.velocity >> mission_phase.i.velocity
    translational.o.position >> ground_navigation.i.truth_position
    translational.o.velocity >> ground_navigation.i.truth_velocity
    ground_navigation.o.position >> coarse_guidance.i.position
    ground_navigation.o.velocity >> coarse_guidance.i.velocity
    ground_navigation.o.estimate >> mission_context.i.ground_estimate
    mission_context.o.estimate >> nominal_sequence.i.context
    estimator.o.q >> nominal_sequence.i.q_est
    estimator.o.w >> nominal_sequence.i.w_est
    fine_guidance.o.q_cmd >> nominal_sequence.i.fine_q_cmd
    fine_guidance.o.w_cmd >> nominal_sequence.i.fine_w_cmd
    fine_guidance.o.fine_acquired >> nominal_sequence.i.fine_acquired
    eps_telemetry.o.state_of_charge_estimate >> nominal_sequence.i.state_of_charge
    eps_telemetry.o.valid >> nominal_sequence.i.eps_valid
    eps_telemetry.o.sample_time_s >> nominal_sequence.i.eps_sample_time_s
    estimator.o.q >> router.i.q_est

    translational.o.position >> sun_environment.i.position
    attitude.o.q >> coarse_sun_sensor.i.q
    sun_environment.o.sun_direction_i >> coarse_sun_sensor.i.sun_direction_i
    sun_environment.o.solar_flux_scale >> coarse_sun_sensor.i.solar_flux_scale
    sun_environment.o.illumination_fraction >> coarse_sun_sensor.i.illumination_fraction
    attitude.o.q >> survival_resources.i.q
    sun_environment.o.sun_direction_i >> survival_resources.i.sun_direction_i
    sun_environment.o.solar_flux_scale >> survival_resources.i.solar_flux_scale
    (
        sun_environment.o.illumination_fraction
        >> survival_resources.i.illumination_fraction
    )
    nominal_sequence.o.load_shed >> survival_resources.i.load_shed_request
    estimator.o.q >> sun_safe_guidance.i.q
    estimator.o.w >> sun_safe_guidance.i.angular_velocity
    coarse_sun_sensor.o.sun_direction_body >> sun_safe_guidance.i.sun_direction_body
    coarse_sun_sensor.o.valid >> sun_safe_guidance.i.sun_sensor_valid

    estimator.o.q >> fine_guidance.i.q_est
    coarse_guidance.o.q_cmd >> fine_guidance.i.coarse_q_cmd
    ground_navigation.o.position >> fine_guidance.i.coarse_position
    ground_navigation.o.velocity >> fine_guidance.i.coarse_velocity
    sun_environment.o.sun_direction_i >> fine_guidance.i.sun_direction_i
    nominal_sequence.o.mode >> router.i.mode
    fine_guidance.o.q_cmd >> router.i.fine_q_cmd
    fine_guidance.o.w_cmd >> router.i.fine_w_cmd
    sun_safe_guidance.o.q_cmd >> router.i.sun_q_cmd
    sun_safe_guidance.o.w_cmd >> router.i.sun_w_cmd

    router.o.q_cmd >> controller.i.q_cmd
    router.o.w_cmd >> controller.i.w_cmd
    estimator.o.q >> controller.i.q
    estimator.o.w >> controller.i.w
    wheel_momentum_estimator.o.h_rw >> controller.i.h_rw
    controller.o.tau_cmd_body >> allocator.i.tau_cmd_body
    _connect_wheels(wheels, allocator, aggregator)
    for index, (wheel, encoder, electrothermal, housekeeping) in enumerate(
        zip(wheels, encoders, wheel_electrothermal, wheel_housekeeping)
    ):
        wheel.o.omega >> encoder.i.omega_true
        # Close the physical controller with encoder measurements.
        encoder.o.omega_measured >> getattr(allocator.i, f"wheel_speed_{index}")
        encoder.o.omega_measured >> getattr(nominal_sequence.i, f"wheel_speed_{index}")
        encoder.o.omega_measured >> getattr(wheel_momentum_estimator.i, f"wheel_speed_{index}")
        housekeeping.o.temperature_measured_c >> getattr(nominal_sequence.i, f"wheel_temperature_{index}")
        wheel.o.motor_torque_demand_nm >> electrothermal.i.motor_torque_demand_nm
        wheel.o.friction_torque_nm >> electrothermal.i.friction_torque_nm
        wheel.o.omega >> electrothermal.i.omega
        allocator.o.enabled_wheels_applied >> electrothermal.i.enabled_wheels
        electrothermal.o.motor_current_a >> housekeeping.i.motor_current_true_a
        electrothermal.o.temperature_c >> housekeeping.i.temperature_true_c
        electrothermal.o.electrical_power_w >> getattr(
            survival_resources.i, f"wheel_power_{index}"
        )
        electrothermal.o.overtemperature >> getattr(
            survival_resources.i, f"wheel_overtemperature_{index}"
        )
    aggregator.o.tau_rw_total >> attitude.i.tau_body
    aggregator.o.h_rw_total >> attitude.i.h_rw_body
    attitude.o.w >> gyroscope.i.angular_velocity
    attitude.o.q >> star_tracker.i.q
    gyroscope.o.measurement >> estimator.i.gyro_measurement
    star_tracker.o.q >> estimator.i.star_tracker_q
    star_tracker.o.valid >> estimator.i.star_tracker_valid
    star_tracker.o.time_tag_s >> estimator.i.star_tracker_time_tag_s

    survival_resources.o.solar_power_w >> eps_acquisition.i.solar_power_true_w
    survival_resources.o.load_power_w >> eps_acquisition.i.load_power_true_w
    survival_resources.o.state_of_charge >> eps_acquisition.i.state_of_charge_true
    coarse_sun_sensor.o.sun_direction_body >> eps_acquisition.i.sun_direction_body
    coarse_sun_sensor.o.signals >> eps_acquisition.i.sun_sensor_signals
    coarse_sun_sensor.o.valid >> eps_acquisition.i.sun_sensor_valid
    nominal_sequence.o.load_shed >> eps_acquisition.i.load_shed
    eps_acquisition.o.packet >> eps_telemetry.i.packet

    attitude.o.q >> look.i.q
    translational.o.position >> look.i.position
    mission_phase.o.phase_id >> science.i.phase_id
    nominal_sequence.o.payload_enabled >> science.i.payload_enabled
    survival_resources.o.essential_power_lost >> science.i.essential_power_lost
    translational.o.position >> recorder.i.position
    translational.o.velocity >> recorder.i.velocity
    attitude.o.q >> recorder.i.q
    attitude.o.w >> recorder.i.w
    controller.o.q_err >> recorder.i.q_err
    controller.o.tau_cmd_body >> recorder.i.tau_cmd_body
    allocator.o.tau_cmd_wheel >> recorder.i.tau_cmd_wheel
    allocator.o.enabled_wheels_applied >> recorder.i.enabled_wheels
    for index, (wheel, encoder, electrothermal, housekeeping) in enumerate(
        zip(wheels, encoders, wheel_electrothermal, wheel_housekeeping)
    ):
        encoder.o.omega_measured >> getattr(recorder.i, f"wheel_speed_{index}")
        wheel.o.wheel_torque >> getattr(recorder.i, f"wheel_torque_{index}")
        wheel.o.momentum_fraction >> getattr(
            recorder.i, f"wheel_momentum_fraction_{index}"
        )
        wheel.o.saturated >> getattr(recorder.i, f"wheel_saturated_{index}")
        electrothermal.o.motor_current_a >> getattr(
            recorder.i, f"wheel_current_true_{index}"
        )
        housekeeping.o.motor_current_measured_a >> getattr(
            recorder.i, f"wheel_current_measured_{index}"
        )
        electrothermal.o.electrical_power_w >> getattr(
            recorder.i, f"wheel_power_{index}"
        )
        electrothermal.o.temperature_c >> getattr(
            recorder.i, f"wheel_temperature_true_{index}"
        )
        housekeeping.o.temperature_measured_c >> getattr(
            recorder.i, f"wheel_temperature_measured_{index}"
        )
        electrothermal.o.overtemperature >> getattr(
            recorder.i, f"wheel_overtemperature_{index}"
        )
    fine_guidance.o.mode >> recorder.i.pointing_mode
    fine_guidance.o.fine_acquired >> recorder.i.fine_acquired
    fine_guidance.o.target_error_deg >> recorder.i.target_error_deg
    fine_guidance.o.fine_noise_deg >> recorder.i.fine_noise_deg
    mission_phase.o.phase_id >> recorder.i.mission_phase_id
    mission_phase.o.true_anomaly_deg >> recorder.i.true_anomaly_deg
    science.o.science_opportunity_s >> recorder.i.science_opportunity_s
    science.o.effective_science_s >> recorder.i.effective_science_s
    science.o.accepted_science_s >> recorder.i.accepted_science_s
    science.o.science_quality >> recorder.i.science_quality
    science.o.pointing_error_deg >> recorder.i.science_pointing_error_deg
    science.o.smear_pixels >> recorder.i.science_smear_pixels
    science.o.payload_enabled >> recorder.i.science_payload_enabled
    sun_environment.o.illumination_fraction >> recorder.i.sun_illumination_fraction
    sun_environment.o.in_eclipse >> recorder.i.in_eclipse
    coarse_sun_sensor.o.valid >> recorder.i.sun_sensor_valid
    coarse_sun_sensor.o.active_sensor_count >> recorder.i.active_sun_sensors
    survival_resources.o.solar_power_w >> recorder.i.solar_power_w
    survival_resources.o.load_power_w >> recorder.i.load_power_w
    survival_resources.o.net_power_w >> recorder.i.net_power_w
    survival_resources.o.survival_net_power_w >> recorder.i.survival_net_power_w
    survival_resources.o.stored_energy_wh >> recorder.i.stored_energy_wh
    survival_resources.o.essential_power_lost >> recorder.i.essential_power_lost
    survival_resources.o.essential_power_loss_time_s >> recorder.i.essential_power_loss_time_s
    survival_resources.o.unserved_essential_energy_wh >> recorder.i.unserved_essential_energy_wh
    survival_resources.o.state_of_charge >> recorder.i.state_of_charge
    survival_resources.o.panel_sun_angle_deg >> recorder.i.panel_sun_angle_deg
    (
        survival_resources.o.thermal_attitude_margin_deg
        >> recorder.i.thermal_attitude_margin_deg
    )
    survival_resources.o.thermal_attitude_safe >> recorder.i.thermal_attitude_safe
    survival_resources.o.wheel_thermal_safe >> recorder.i.wheel_thermal_safe
    survival_resources.o.survival_time_margin_s >> recorder.i.survival_time_margin_s
    survival_resources.o.survival_ready >> recorder.i.survival_ready
    eps_telemetry.o.bus_voltage_measured_v >> recorder.i.bus_voltage_measured_v
    (
        eps_telemetry.o.solar_array_current_measured_a
        >> recorder.i.solar_array_current_measured_a
    )
    eps_telemetry.o.battery_current_measured_a >> recorder.i.battery_current_measured_a
    eps_telemetry.o.state_of_charge_estimate >> recorder.i.state_of_charge_estimate
    eps_telemetry.o.sample_time_s >> recorder.i.eps_sample_time_s
    eps_telemetry.o.valid >> recorder.i.eps_valid
    sun_safe_guidance.o.sun_error_deg >> recorder.i.sun_safe_error_deg
    sun_safe_guidance.o.acquired >> recorder.i.sun_safe_acquired
    nominal_sequence.o.mode >> recorder.i.command_mode
    nominal_sequence.o.load_shed >> recorder.i.load_shed
    nominal_sequence.o.phase_id >> recorder.i.nominal_phase_id
    nominal_sequence.o.encounter_ready >> recorder.i.encounter_ready

    trajectory_path: Path | None = None
    if cfg.output.trajectory_animation:
        trajectory_path = output_dir / "trajectory_look.gif"
        animator = NodeTrajectoryAnimator(
            output_path=trajectory_path,
            fps=cfg.output.trajectory_fps,
            enabled=True,
            name="trajectory_animator",
        )
        animator.period = 100.0
        system.add_node(animator)
        translational.o.position >> animator.i.position
        look.o.look_vec >> animator.i.look_vec

    rendered_path: Path | None = None
    if cfg.output.render_video:
        rendered_path = output_dir / "camera_render.gif"
        camera = _build_camera_node(cfg)
        collector = NodeFrameCollector(
            output_path=rendered_path,
            output_mask_path=output_dir / "camera_mask_render.gif",
            fps=max(cfg.output.render_fps, 1e-6),
            name="render_collector",
        )
        collector.frequency = cfg.output.render_fps
        system.add_node(camera)
        system.add_node(collector)
        translational.o.position >> camera.i.position
        attitude.o.q >> camera.i.q
        translational.o.velocity >> camera.i.velocity
        attitude.o.w >> camera.i.w
        sun_environment.o.sun_direction_i >> camera.i.sun_direction_i
        camera.o.image >> collector.i.image
        camera.o.asteroid_mask >> collector.i.mask

    return system, FlybyArtifacts(
        output_dir=output_dir,
        trajectory_animation=trajectory_path,
        log_csv=log_prefix.with_suffix(".csv"),
        log_npz=log_prefix.with_suffix(".npz"),
        rendered_video=rendered_path,
    )


def mission_power_lost(system: NodeSystem) -> bool:
    """Evaluator-only essential-bus terminal; safing thresholds are not death.

    This lower-bound event does not certify all discretionary loads are served
    before loss. Detailed brownout/load-priority and restart are not modeled.
    """
    return bool(system.get_node("survival_resources").o.essential_power_lost.read().value)


def run_flyby(
    cfg: FlybyRunConfig,
    *,
    fault_scenario: str = "none",
    fault_parameters: FaultScenarioParameters | None = None,
) -> FlybyArtifacts:
    """Execute one nominal or named-fault baseline simulation."""
    effective = replace(
        _effective_flyby_config(cfg.flyby), randomize_initial_conditions=False
    )
    run_cfg = replace(cfg, flyby=effective)
    system, artifacts = build_flyby_system(run_cfg)
    artifacts.output_dir.mkdir(parents=True, exist_ok=True)
    fault_parameters = fault_parameters or FaultScenarioParameters()
    if fault_scenario != "none":
        anomaly_targets = [fault_parameters.start_true_anomaly_deg]
        if fault_scenario == "wheel_rapid_double_failure":
            anomaly_targets.append(
                fault_parameters.start_true_anomaly_deg
                + fault_parameters.secondary_fault_anomaly_offset_deg
            )
        if any(
            abs(target) >= run_cfg.flyby.external_angle_deg
            for target in anomaly_targets
        ):
            raise ValueError("Fault onset lies outside the hyperbolic anomaly branch")
    faults = apply_fault_scenario(
        system,
        fault_scenario,
        parameters=fault_parameters,
    )
    log_dir = artifacts.output_dir / "syssim_logs"
    with torch.inference_mode():
        system.simulate(
            t_f=run_cfg.sim.duration_s,
            dt=run_cfg.sim.dt_s,
            log_dir=log_dir,
            log_values=False,
            log_faults=True,
            save_dir=str(artifacts.output_dir),
            stop_when=mission_power_lost,
        )
    write_run_outputs(
        system=system,
        artifacts=artifacts,
        cfg=run_cfg,
        fault_scenario=fault_scenario,
        fault_parameters=fault_parameters,
        syssim_log_dir=log_dir,
        faults=faults,
    )
    return artifacts
