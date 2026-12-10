"""Sun sensing, resource prediction, and Sun-safe guidance support."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
from syssim.core import (
    EmptySpec,
    InputPort,
    Node,
    NodeParameter,
    OutputPort,
    input_port,
    output_port,
    parameter,
)

from ..common import (
    as_tensor,
    identity_quaternion,
    normalize,
    normalize_quaternion_wxyz,
    quat_apply_wxyz,
    quat_conjugate_wxyz,
    quat_multiply_wxyz,
    to_bool,
    to_float,
    zeros,
)

CSS_NORMALS = tuple(
    tuple(float(value) for value in np.asarray([x, y, z], dtype=float) / np.sqrt(3.0))
    for x in (-1.0, 1.0)
    for y in (-1.0, 1.0)
    for z in (-1.0, 1.0)
)


@dataclass
class SunEnvironmentConfig:
    """Notional Sun and asteroid-occultation environment."""

    sun_direction_i: tuple[float, float, float] = (1.0, 0.2, 0.1)
    solar_distance_au: float = 2.77
    occulting_radius_m: float = 469_700.0


@dataclass
class NodeSunEnvironmentInputs:
    position: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))


@dataclass
class NodeSunEnvironmentOutputs:
    sun_direction_i: OutputPort[np.ndarray] = output_port(
        np.ndarray, dtype=float, shape=(3,)
    )
    solar_flux_scale: OutputPort[float] = output_port(float)
    illumination_fraction: OutputPort[float] = output_port(float)
    in_eclipse: OutputPort[bool] = output_port(bool)
    eclipse_clearance_m: OutputPort[float] = output_port(float)


class NodeSunEnvironment(
    Node[
        NodeSunEnvironmentInputs,
        NodeSunEnvironmentOutputs,
        EmptySpec,
        SunEnvironmentConfig,
    ]
):
    """Provide Sun direction, inverse-square flux, and point-source eclipse.

    Basis: Basilisk's eclipse/CSS scenario propagates an illumination fraction
    into Sun sensing. This systems-level version uses a spherical asteroid and
    binary point-source shadow, which is sufficient to expose eclipse margins
    without adding ephemeris or penumbra dynamics.
    https://avslab.github.io/basilisk/develop/_modules/scenario_AttEclipse.html
    """

    Inputs = NodeSunEnvironmentInputs
    Outputs = NodeSunEnvironmentOutputs
    Config = SunEnvironmentConfig

    def __init__(self, config: SunEnvironmentConfig | None = None, **kwargs):
        super().__init__(config=config, **kwargs)
        self._sun_direction = normalize(self.config.sun_direction_i)

    def update(self, sim_time: float):
        position = self.i.position.read().value
        if position is None:
            position = zeros(3)
        elif not torch.is_tensor(position):
            position = as_tensor(position)
        along_ray = -torch.dot(position, self._sun_direction)
        closest = position + torch.clamp(along_ray, min=0.0) * self._sun_direction
        clearance = torch.linalg.norm(closest) - self.config.occulting_radius_m
        eclipsed = (along_ray > 0.0) & (clearance < 0.0)

        self.o.sun_direction_i.write(self._sun_direction, sim_time)
        self.o.solar_flux_scale.write(
            as_tensor(1.0 / self.config.solar_distance_au**2), sim_time
        )
        self.o.illumination_fraction.write(
            torch.where(eclipsed, as_tensor(0.0), as_tensor(1.0)), sim_time
        )
        self.o.in_eclipse.write(bool(to_bool(eclipsed)), sim_time)
        self.o.eclipse_clearance_m.write(clearance, sim_time)


@dataclass
class CoarseSunSensorConfig:
    """Redundant cosine-response coarse Sun sensor cluster."""

    sensor_normals_body: tuple[tuple[float, float, float], ...] = CSS_NORMALS
    field_of_view_deg: float = 89.0
    signal_threshold: float = 0.005
    noise_std: float = 0.001
    bias_std: float = 0.001
    minimum_active_sensors: int = 2
    rng_seed: int = 31


@dataclass
class NodeCoarseSunSensorInputs:
    q: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(4,))
    sun_direction_i: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(3,)
    )
    solar_flux_scale: InputPort[float] = input_port(float)
    illumination_fraction: InputPort[float] = input_port(float)


@dataclass
class NodeCoarseSunSensorOutputs:
    sun_direction_body: OutputPort[np.ndarray] = output_port(
        np.ndarray, dtype=float, shape=(3,)
    )
    signals: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(8,))
    valid: OutputPort[bool] = output_port(bool)
    active_sensor_count: OutputPort[int] = output_port(int)
    residual_rms: OutputPort[float] = output_port(float)
    confidence: OutputPort[float] = output_port(float)


class NodeCoarseSunSensor(
    Node[
        NodeCoarseSunSensorInputs,
        NodeCoarseSunSensorOutputs,
        EmptySpec,
        CoarseSunSensorConfig,
    ]
):
    """Estimate body-frame Sun heading from eight notional coarse sensors.

    Basis: the Basilisk CSS model uses cosine/FOV response, distance and eclipse
    scaling, fixed bias, and Gaussian noise; its CSS WLS estimator uses a
    minimum-norm fit. Two nonparallel measurements are accepted here for coarse
    acquisition because the known unit-vector constraint and inactive-sensor
    hemisphere resolve the remaining ambiguity; eight diagonal normals provide
    compact all-sky coverage rather than replicate a mission's accommodation.
    https://avslab.github.io/basilisk/_downloads/5a5aa3cb20faf38a4d8da52afc25a9b6/Basilisk-CoarseSunSensor-20170803.pdf
    https://avslab.github.io/basilisk/develop/Documentation/fswAlgorithms/attDetermination/CSSEst/cssWlsEst.html
    """

    Inputs = NodeCoarseSunSensorInputs
    Outputs = NodeCoarseSunSensorOutputs
    Config = CoarseSunSensorConfig

    def __init__(self, config: CoarseSunSensorConfig | None = None, **kwargs):
        super().__init__(config=config, **kwargs)
        if len(self.config.sensor_normals_body) != 8:
            raise ValueError(
                "The coarse Sun sensor cluster must define eight sensor normals"
            )
        self._normals = as_tensor(self.config.sensor_normals_body)

    def initialize(self):
        self._rng = np.random.default_rng(self.config.rng_seed)
        self._bias = as_tensor(self._rng.normal(0.0, self.config.bias_std, size=8))

    def update(self, sim_time: float):
        q = self.i.q.read().value
        sun_i = self.i.sun_direction_i.read().value
        flux = self.i.solar_flux_scale.read().value
        illumination = self.i.illumination_fraction.read().value
        if q is None or sun_i is None or flux is None or illumination is None:
            self._write_invalid(sim_time)
            return

        sun_body = normalize(quat_apply_wxyz(quat_conjugate_wxyz(q), normalize(sun_i)))
        cos_incidence = self._normals @ sun_body
        fov_gate = cos_incidence >= np.cos(np.deg2rad(self.config.field_of_view_deg))
        clean = torch.where(fov_gate, torch.clamp(cos_incidence, min=0.0), 0.0)
        clean = clean * flux * illumination
        noise = as_tensor(self._rng.normal(0.0, self.config.noise_std, size=8))
        signals = torch.clamp(clean + self._bias + noise, min=0.0)
        active = signals >= self.config.signal_threshold
        active_count = int(active.sum().item())

        valid = active_count >= self.config.minimum_active_sensors
        estimate = zeros(3)
        residual_rms = as_tensor(0.0)
        confidence = as_tensor(0.0)
        if valid:
            measurement_matrix = self._normals[active]
            fitted_vector = torch.linalg.pinv(measurement_matrix) @ signals[active]
            estimate = normalize(fitted_vector)
            residual = measurement_matrix @ fitted_vector - signals[active]
            residual_rms = torch.sqrt(torch.mean(residual**2))
            relative_residual = residual_rms / torch.clamp(torch.max(signals), min=1e-9)
            confidence = torch.clamp(torch.exp(-5.0 * relative_residual), 0.0, 1.0)

        self.o.sun_direction_body.write(estimate, sim_time)
        self.o.signals.write(signals, sim_time)
        self.o.valid.write(valid, sim_time)
        self.o.active_sensor_count.write(active_count, sim_time)
        self.o.residual_rms.write(residual_rms, sim_time)
        self.o.confidence.write(confidence, sim_time)

    def _write_invalid(self, sim_time: float) -> None:
        self.o.sun_direction_body.write(zeros(3), sim_time)
        self.o.signals.write(zeros(8), sim_time)
        self.o.valid.write(False, sim_time)
        self.o.active_sensor_count.write(0, sim_time)
        self.o.residual_rms.write(as_tensor(0.0), sim_time)
        self.o.confidence.write(as_tensor(0.0), sim_time)


@dataclass
class SurvivalResourcesConfig:
    """Low-fidelity power balance and thermal-attitude constraints."""

    panel_normal_body: tuple[float, float, float] = (0.0, 0.0, 1.0)
    solar_array_power_1au_w: float = 1600.0
    # Sized above the 1.46 kWh analytical minimum for the default 10 h flyby,
    # leaving about 20% capacity margin while preserving meaningful depletion.
    battery_capacity_wh: float = 1800.0
    initial_state_of_charge: float = 0.8
    # Base spacecraft loads exclude the four 2 W wheel-drive electronics loads.
    nominal_load_w: float = 172.0
    survival_load_w: float = 62.0
    minimum_survival_soc: float = 0.2
    maximum_thermal_sun_angle_deg: float = 25.0
    required_survival_time_s: float = 24.0 * 3600.0
    maximum_prediction_horizon_s: float = 30.0 * 24.0 * 3600.0


@dataclass
class NodeSurvivalResourcesInputs:
    q: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(4,))
    sun_direction_i: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(3,)
    )
    solar_flux_scale: InputPort[float] = input_port(float)
    illumination_fraction: InputPort[float] = input_port(float)
    load_shed_request: InputPort[bool] = input_port(bool)
    wheel_power_0: InputPort[float] = input_port(float)
    wheel_power_1: InputPort[float] = input_port(float)
    wheel_power_2: InputPort[float] = input_port(float)
    wheel_power_3: InputPort[float] = input_port(float)
    wheel_overtemperature_0: InputPort[bool] = input_port(bool)
    wheel_overtemperature_1: InputPort[bool] = input_port(bool)
    wheel_overtemperature_2: InputPort[bool] = input_port(bool)
    wheel_overtemperature_3: InputPort[bool] = input_port(bool)


@dataclass
class NodeSurvivalResourcesOutputs:
    generation_cap_w: OutputPort[float] = output_port(float)
    solar_power_w: OutputPort[float] = output_port(float)
    load_power_w: OutputPort[float] = output_port(float)
    net_power_w: OutputPort[float] = output_port(float)
    survival_net_power_w: OutputPort[float] = output_port(float)
    stored_energy_wh: OutputPort[float] = output_port(float)
    state_of_charge: OutputPort[float] = output_port(float)
    panel_sun_angle_deg: OutputPort[float] = output_port(float)
    thermal_attitude_margin_deg: OutputPort[float] = output_port(float)
    thermal_attitude_safe: OutputPort[bool] = output_port(bool)
    wheel_thermal_safe: OutputPort[bool] = output_port(bool)
    survival_time_s: OutputPort[float] = output_port(float)
    survival_time_margin_s: OutputPort[float] = output_port(float)
    survival_ready: OutputPort[bool] = output_port(bool)
    # Evaluator-only mission-loss evidence, not extra onboard sensor channels.
    essential_power_lost: OutputPort[bool] = output_port(bool)
    essential_power_loss_time_s: OutputPort[float] = output_port(float)
    unserved_essential_energy_wh: OutputPort[float] = output_port(float)


@dataclass
class NodeSurvivalResourcesParameters:
    """Faultable resource-generation boundary for controlled warning/redlines."""

    generation_cap_w: NodeParameter[float] = parameter(float("inf"), value_type=float)


class NodeSurvivalResources(
    Node[
        NodeSurvivalResourcesInputs,
        NodeSurvivalResourcesOutputs,
        NodeSurvivalResourcesParameters,
        SurvivalResourcesConfig,
    ]
):
    """Integrate a systems-level energy ledger and safe-attitude margins.

    Basis: Basilisk's low-fidelity power demo couples body-fixed panel incidence,
    eclipse, constant loads, and Euler-integrated battery energy. The thermal
    output here is intentionally an attitude-envelope margin, not a temperature
    model; LRO safe mode identifies power-positive and thermally safe Sun
    pointing as the operational objective.
    https://avslab.github.io/basilisk/examples/scenarioPowerDemo.html
    https://avslab.github.io/basilisk/develop/Documentation/simulation/power/simpleBattery/simpleBattery.html
    https://ntrs.nasa.gov/api/citations/20100014251/downloads/20100014251.pdf

    Our additional evaluator event is a conservative lower bound on loss of
    powered autonomous operation, NOT battery destruction or a voltage model:
    even ideal priority shedding cannot serve the existing survival base load
    when max(0, (P_essential-P_solar)*dt/3600-E_previous) Wh is positive. Wheel
    and discretionary loads are excluded from this bound but still deplete the
    actual ledger. Use the same current-input Euler interval as that ledger;
    the event time is the first completed failing step, not substep precision.
    A zero-energy battery powered by adequate sunlight is not a loss. SOC and
    temperature safing limits are not terminal criteria. The event stays latched
    if power returns because restart is outside the scenario; regulated-bus EPS
    telemetry is only an approximation up to this event, not a brownout model.
    Graph-level stopping, science inhibition and utility are separate consumers.
    """

    Inputs = NodeSurvivalResourcesInputs
    Outputs = NodeSurvivalResourcesOutputs
    Parameters = NodeSurvivalResourcesParameters
    Config = SurvivalResourcesConfig

    def __init__(self, config: SurvivalResourcesConfig | None = None, **kwargs):
        super().__init__(config=config, **kwargs)
        self._panel_normal = normalize(self.config.panel_normal_body)

    def initialize(self):
        self._last_time: float | None = None
        self._stored_energy_wh = as_tensor(
            self.config.battery_capacity_wh * self.config.initial_state_of_charge
        )
        self._essential_power_lost = False
        self._essential_power_loss_time_s = -1.0
        self._unserved_essential_energy_wh = 0.0
        self.o.essential_power_lost.write(False, 0.0)
        self.o.essential_power_loss_time_s.write(-1.0, 0.0)
        self.o.unserved_essential_energy_wh.write(0.0, 0.0)

    def update(self, sim_time: float):
        if not np.isfinite(sim_time) or (self._last_time is not None and sim_time < self._last_time):
            raise ValueError("Resource ledger requires finite, nondecreasing time")
        q = self.i.q.read().value
        sun_i = self.i.sun_direction_i.read().value
        flux = self.i.solar_flux_scale.read().value
        illumination = self.i.illumination_fraction.read().value
        if q is None or sun_i is None or flux is None or illumination is None:
            return

        panel_i = normalize(quat_apply_wxyz(q, self._panel_normal))
        sun_i = normalize(sun_i)
        incidence = torch.clamp(torch.dot(panel_i, sun_i), 0.0, 1.0)
        raw_solar_power = (
            self.config.solar_array_power_1au_w * flux * illumination * incidence
        )
        generation_cap = float(self.p.generation_cap_w.value)
        solar_power = torch.clamp(raw_solar_power, max=generation_cap)
        load_shed = self.i.load_shed_request.read().value
        base_load = (
            self.config.survival_load_w
            if load_shed is not None and to_bool(load_shed)
            else self.config.nominal_load_w
        )
        wheel_power = sum(
            0.0
            if (value := getattr(self.i, f"wheel_power_{index}").read().value) is None
            else to_float(value)
            for index in range(4)
        )
        load = base_load + wheel_power
        net_power = solar_power - load
        survival_net_power = solar_power - (self.config.survival_load_w + wheel_power)

        dt = 0.0 if self._last_time is None else max(0.0, sim_time - self._last_time)
        energy_before_wh, solar_w = to_float(self._stored_energy_wh), to_float(solar_power)
        essential_w = self.config.survival_load_w
        if (not np.isfinite((energy_before_wh, solar_w, load, essential_w, dt)).all()
                or min(energy_before_wh, solar_w, load, essential_w) < 0):
            raise ValueError("Resource ledger requires finite, nonnegative energy and powers")
        if dt > 0.0:
            required_wh = max(0.0, (essential_w - solar_w) * dt / 3600.0)
            deficit_wh = max(0.0, required_wh - energy_before_wh)
            # Arithmetic roundoff only, scaled to this subtraction's operands;
            # no physical energy allowance or tunable mission-loss threshold.
            roundoff_wh = 8.0 * torch.finfo(self._stored_energy_wh.dtype).eps * max(
                required_wh, energy_before_wh
            )
            if deficit_wh > roundoff_wh:
                self._unserved_essential_energy_wh += deficit_wh
                if not self._essential_power_lost:
                    self._essential_power_lost = True
                    self._essential_power_loss_time_s = float(sim_time)
        self._last_time = float(sim_time)
        self._stored_energy_wh = torch.clamp(
            self._stored_energy_wh + net_power * dt / 3600.0,
            0.0,
            self.config.battery_capacity_wh,
        )
        soc = self._stored_energy_wh / self.config.battery_capacity_wh
        sun_angle = torch.rad2deg(
            torch.acos(torch.clamp(torch.dot(panel_i, sun_i), -1.0, 1.0))
        )
        thermal_margin = self.config.maximum_thermal_sun_angle_deg - sun_angle
        thermal_safe = thermal_margin >= 0.0
        wheel_thermal_safe = not any(
            False
            if (value := getattr(self.i, f"wheel_overtemperature_{index}").read().value)
            is None
            else to_bool(value)
            for index in range(4)
        )
        usable_energy_wh = torch.clamp(
            self._stored_energy_wh
            - self.config.minimum_survival_soc * self.config.battery_capacity_wh,
            min=0.0,
        )
        depletion_time = torch.where(
            survival_net_power >= 0.0,
            as_tensor(self.config.maximum_prediction_horizon_s),
            torch.clamp(
                usable_energy_wh / torch.clamp(-survival_net_power, min=1e-9) * 3600.0,
                max=self.config.maximum_prediction_horizon_s,
            ),
        )
        survival_margin = depletion_time - self.config.required_survival_time_s
        survival_ready = (
            (soc >= self.config.minimum_survival_soc)
            & (survival_net_power >= 0.0)
            & thermal_safe
            & wheel_thermal_safe
        )

        self.o.generation_cap_w.write(as_tensor(generation_cap), sim_time)
        self.o.solar_power_w.write(solar_power, sim_time)
        self.o.load_power_w.write(as_tensor(load), sim_time)
        self.o.net_power_w.write(net_power, sim_time)
        self.o.survival_net_power_w.write(survival_net_power, sim_time)
        self.o.stored_energy_wh.write(self._stored_energy_wh, sim_time)
        self.o.state_of_charge.write(soc, sim_time)
        self.o.panel_sun_angle_deg.write(sun_angle, sim_time)
        self.o.thermal_attitude_margin_deg.write(thermal_margin, sim_time)
        self.o.thermal_attitude_safe.write(to_bool(thermal_safe), sim_time)
        self.o.wheel_thermal_safe.write(bool(wheel_thermal_safe), sim_time)
        self.o.survival_time_s.write(depletion_time, sim_time)
        self.o.survival_time_margin_s.write(survival_margin, sim_time)
        self.o.survival_ready.write(to_bool(survival_ready), sim_time)
        self.o.essential_power_lost.write(self._essential_power_lost, sim_time)
        self.o.essential_power_loss_time_s.write(self._essential_power_loss_time_s, sim_time)
        self.o.unserved_essential_energy_wh.write(self._unserved_essential_energy_wh, sim_time)


@dataclass
class SunSafeGuidanceConfig:
    """Coarse Sun-acquisition command configuration."""

    panel_normal_body: tuple[float, float, float] = (0.0, 0.0, 1.0)
    acquisition_tolerance_deg: float = 10.0
    maximum_settled_rate_rads: float = float(np.deg2rad(0.1))


@dataclass
class SafeModeSupportConfig:
    """Configuration for Sun sensing, resources, and Sun-safe guidance."""

    sun_environment: SunEnvironmentConfig = field(default_factory=SunEnvironmentConfig)
    coarse_sun_sensor: CoarseSunSensorConfig = field(
        default_factory=CoarseSunSensorConfig
    )
    survival_resources: SurvivalResourcesConfig = field(
        default_factory=SurvivalResourcesConfig
    )
    sun_safe_guidance: SunSafeGuidanceConfig = field(
        default_factory=SunSafeGuidanceConfig
    )


@dataclass
class NodeSunSafeGuidanceInputs:
    q: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(4,))
    angular_velocity: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(3,)
    )
    sun_direction_body: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(3,)
    )
    sun_sensor_valid: InputPort[bool] = input_port(bool)


@dataclass
class NodeSunSafeGuidanceOutputs:
    q_cmd: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(4,))
    w_cmd: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=float, shape=(3,))
    sun_error_deg: OutputPort[float] = output_port(float)
    acquired: OutputPort[bool] = output_port(bool)
    command_valid: OutputPort[bool] = output_port(bool)


def _alignment_quaternion(source, target) -> torch.Tensor:
    source = normalize(source)
    target = normalize(target)
    dot = torch.clamp(torch.dot(source, target), -1.0, 1.0)
    if to_bool(dot < -1.0 + 1e-8):
        reference = as_tensor([1.0, 0.0, 0.0])
        if to_bool(torch.abs(source[0]) > 0.9):
            reference = as_tensor([0.0, 1.0, 0.0])
        return torch.cat(
            (as_tensor([0.0]), normalize(torch.linalg.cross(source, reference)))
        )
    return normalize_quaternion_wxyz(
        torch.cat(((1.0 + dot).reshape(1), torch.linalg.cross(source, target)))
    )


class NodeSunSafeGuidance(
    Node[
        NodeSunSafeGuidanceInputs,
        NodeSunSafeGuidanceOutputs,
        EmptySpec,
        SunSafeGuidanceConfig,
    ]
):
    """Produce, but do not select, a coarse solar-array-to-Sun command.

    Basis: LRO Sun Safe uses coarse Sun sensors, rate sensing, reaction wheels,
    and solar-inertial pointing; Basilisk's sunSafePoint similarly consumes a
    body Sun estimate and rate information. This node emits a candidate command
    only, leaving mode selection to the future recovery policy.
    https://ntrs.nasa.gov/api/citations/20100014251/downloads/20100014251.pdf
    https://avslab.github.io/basilisk/develop/_modules/scenario_AttEclipse.html
    """

    Inputs = NodeSunSafeGuidanceInputs
    Outputs = NodeSunSafeGuidanceOutputs
    Config = SunSafeGuidanceConfig

    def __init__(self, config: SunSafeGuidanceConfig | None = None, **kwargs):
        super().__init__(config=config, **kwargs)
        self._panel_normal = normalize(self.config.panel_normal_body)

    def update(self, sim_time: float):
        q = self.i.q.read().value
        angular_velocity = self.i.angular_velocity.read().value
        sun_body = self.i.sun_direction_body.read().value
        sensor_valid = self.i.sun_sensor_valid.read().value
        if (
            q is None
            or angular_velocity is None
            or sun_body is None
            or sensor_valid is None
            or not to_bool(sensor_valid)
        ):
            self.o.q_cmd.write(
                identity_quaternion() if q is None else normalize_quaternion_wxyz(q),
                sim_time,
            )
            self.o.w_cmd.write(zeros(3), sim_time)
            self.o.sun_error_deg.write(as_tensor(180.0), sim_time)
            self.o.acquired.write(False, sim_time)
            self.o.command_valid.write(False, sim_time)
            return

        q = normalize_quaternion_wxyz(q)
        angular_velocity = (
            angular_velocity
            if torch.is_tensor(angular_velocity)
            else as_tensor(angular_velocity)
        )
        sun_body = normalize(sun_body)
        sun_i = normalize(quat_apply_wxyz(q, sun_body))
        panel_i = normalize(quat_apply_wxyz(q, self._panel_normal))
        q_cmd = normalize_quaternion_wxyz(
            quat_multiply_wxyz(_alignment_quaternion(panel_i, sun_i), q)
        )
        error_deg = torch.rad2deg(
            torch.acos(torch.clamp(torch.dot(self._panel_normal, sun_body), -1.0, 1.0))
        )
        acquired = (error_deg <= self.config.acquisition_tolerance_deg) & (
            torch.linalg.norm(angular_velocity) <= self.config.maximum_settled_rate_rads
        )

        self.o.q_cmd.write(q_cmd, sim_time)
        self.o.w_cmd.write(zeros(3), sim_time)
        self.o.sun_error_deg.write(error_deg, sim_time)
        self.o.acquired.write(to_bool(acquired), sim_time)
        self.o.command_valid.write(True, sim_time)
