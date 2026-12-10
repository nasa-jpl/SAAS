"""Low-order reaction-wheel electro-thermal and housekeeping models.

EPS acquisition follows completed plant/CSS/command updates on its configured
onboard cadence. A separate stateful delivery node publishes that immutable
packet one acquisition period later. This explicit sample-and-hold keeps sensor
epochs independent of physics integration steps and breaks the resource/control
feedback cycle without interpolating measurements.
"""

# Port factories return dataclass Fields, not shared mutable default instances.
# ruff: noqa: RUF009

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from syssim.core import (
    EmptySpec,
    InputPort,
    Node,
    NodeDifferential,
    OutputPort,
    input_port,
    output_port,
)

from ..common import as_tensor, to_bool, to_float, to_numpy


@dataclass
class WheelElectroThermalConfig:
    """One-state motor electrical and mounting-interface thermal model."""

    torque_constant_nm_per_a: float = 0.04
    winding_resistance_ohm: float = 1.5
    electronics_idle_power_w: float = 2.0
    thermal_capacity_j_per_k: float = 2000.0
    mounting_conductance_w_per_k: float = 0.30
    mounting_temperature_c: float = 20.0
    initial_temperature_c: float = 20.0
    maximum_temperature_c: float = 70.0


def wheel_heat_w(current, speed, friction, enabled, config):
    """Lumped non-regenerative drive heat for a wheel and its motor electronics.

    Braking energy must be stored or dissipated; see maxon's drive guidance:
    https://support.maxongroup.com/hc/en-us/articles/360006243333.
    We assume all recovered shaft power is dumped locally into this assembly's
    thermal mass. This is a conservative mounting assumption, not measured RWA
    hardware. End-step quadrature and ideal speed clipping remain approximations.
    """
    current, speed = np.asarray(current), np.asarray(speed)
    return (np.where(enabled, config.electronics_idle_power_w, 0.)
            + current**2 * config.winding_resistance_ohm
            + np.abs(friction * speed)
            + np.maximum(-config.torque_constant_nm_per_a * current * speed, 0.))


@dataclass
class NodeWheelElectroThermalInputs:
    motor_torque_demand_nm: InputPort[float] = input_port(float)
    friction_torque_nm: InputPort[float] = input_port(float)
    omega: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(1,))
    enabled_wheels: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=bool, shape=(4,)
    )


@dataclass
class NodeWheelElectroThermalOutputs:
    motor_current_a: OutputPort[float] = output_port(float)
    electrical_power_w: OutputPort[float] = output_port(float)
    heat_dissipation_w: OutputPort[float] = output_port(float)
    temperature_c: OutputPort[float] = output_port(float)
    overtemperature: OutputPort[bool] = output_port(bool)


class NodeWheelElectroThermal(
    Node[
        NodeWheelElectroThermalInputs,
        NodeWheelElectroThermalOutputs,
        EmptySpec,
        WheelElectroThermalConfig,
    ]
):
    """Compute wheel current, power, and a first-order housing temperature.

    Electrical input is idle electronics plus copper loss and positive shaft
    power. Regeneration to the bus is omitted; braking shaft power is dissipated
    locally. Thermal state includes electronics/copper/bearing/braking losses
    and a fixed hot-case mounting boundary.
    """

    Inputs = NodeWheelElectroThermalInputs
    Outputs = NodeWheelElectroThermalOutputs
    Config = WheelElectroThermalConfig

    def __init__(
        self,
        wheel_idx: int,
        config: WheelElectroThermalConfig | None = None,
        **kwargs,
    ):
        self._wheel_idx = int(wheel_idx)
        super().__init__(config=config, **kwargs)

    def initialize(self) -> None:
        self._last_time: float | None = None
        self._temperature_c = float(self.config.initial_temperature_c)

    def depends(self):
        # The differential wheel consumed the previous applied drive command.
        # Use that same mask, before allocation changes it for the next step.
        return list(dict.fromkeys(port.source.node for port in self.iter_input_ports()
                    if port.source is not None and port.attr_name != "enabled_wheels"))

    def update(self, sim_time: float) -> None:
        torque = self.i.motor_torque_demand_nm.read().value
        friction = self.i.friction_torque_nm.read().value
        omega = self.i.omega.read().value
        enabled_value = self.i.enabled_wheels.read().value
        enabled = True
        if enabled_value is not None:
            enabled = bool(
                np.asarray(enabled_value, dtype=bool).reshape(4)[self._wheel_idx]
            )

        torque = 0.0 if torque is None or not enabled else to_float(torque)
        friction = 0.0 if friction is None else to_float(friction)
        speed = 0.0 if omega is None else to_float(as_tensor(omega).reshape(-1)[0])
        current = torque / max(float(self.config.torque_constant_nm_per_a), 1e-12)
        idle = float(self.config.electronics_idle_power_w) if enabled else 0.0
        copper = current * current * float(self.config.winding_resistance_ohm)
        shaft_input = max(torque * speed, 0.0)
        electrical_power = idle + copper + shaft_input
        heat = float(wheel_heat_w(current, speed, friction, enabled, self.config))

        dt = (
            0.0
            if self._last_time is None
            else max(0.0, float(sim_time) - self._last_time)
        )
        self._last_time = float(sim_time)
        conductance = max(float(self.config.mounting_conductance_w_per_k), 1e-12)
        capacity = max(float(self.config.thermal_capacity_j_per_k), 1e-12)
        equilibrium = float(self.config.mounting_temperature_c) + heat / conductance
        decay = np.exp(-conductance * dt / capacity)
        self._temperature_c = equilibrium + (self._temperature_c - equilibrium) * decay

        self.o.motor_current_a.write(float(current), sim_time)
        self.o.electrical_power_w.write(float(electrical_power), sim_time)
        self.o.heat_dissipation_w.write(float(heat), sim_time)
        self.o.temperature_c.write(float(self._temperature_c), sim_time)
        self.o.overtemperature.write(
            self._temperature_c >= float(self.config.maximum_temperature_c), sim_time
        )


@dataclass
class WheelHousekeepingConfig:
    """Sampled current and thermistor telemetry accuracy."""

    sample_period_s: float = 0.5
    current_noise_std_a: float = 0.02
    current_quantization_a: float = 0.01
    temperature_noise_std_c: float = 0.10
    temperature_quantization_c: float = 0.10
    rng_seed: int = 211


@dataclass
class NodeWheelHousekeepingSensorInputs:
    motor_current_true_a: InputPort[float] = input_port(float)
    temperature_true_c: InputPort[float] = input_port(float)


@dataclass
class NodeWheelHousekeepingSensorOutputs:
    motor_current_measured_a: OutputPort[float] = output_port(float)
    temperature_measured_c: OutputPort[float] = output_port(float)
    sample_time_s: OutputPort[float] = output_port(float)
    valid: OutputPort[bool] = output_port(bool)


class NodeWheelHousekeepingSensor(
    Node[
        NodeWheelHousekeepingSensorInputs,
        NodeWheelHousekeepingSensorOutputs,
        EmptySpec,
        WheelHousekeepingConfig,
    ]
):
    """Publish noisy, quantized wheel housekeeping without exposing truth."""

    Inputs = NodeWheelHousekeepingSensorInputs
    Outputs = NodeWheelHousekeepingSensorOutputs
    Config = WheelHousekeepingConfig

    def __init__(
        self,
        wheel_idx: int,
        config: WheelHousekeepingConfig | None = None,
        **kwargs,
    ):
        self._wheel_idx = int(wheel_idx)
        cfg = config or WheelHousekeepingConfig()
        super().__init__(config=cfg, sample_period=cfg.sample_period_s, **kwargs)

    def initialize(self) -> None:
        self._rng = np.random.default_rng(self.config.rng_seed + self._wheel_idx)
        self.o.motor_current_measured_a.write(0.0, 0.0)
        self.o.temperature_measured_c.write(0.0, 0.0)
        self.o.sample_time_s.write(0.0, 0.0)
        self.o.valid.write(False, 0.0)

    @staticmethod
    def _quantize(value: float, quantum: float) -> float:
        return value if quantum <= 0.0 else round(value / quantum) * quantum

    def update(self, sim_time: float) -> None:
        current = self.i.motor_current_true_a.read().value
        temperature = self.i.temperature_true_c.read().value
        if current is None or temperature is None:
            self.o.valid.write(False, sim_time)
            return
        current_measured = to_float(current) + float(
            self._rng.normal(0.0, self.config.current_noise_std_a)
        )
        temperature_measured = to_float(temperature) + float(
            self._rng.normal(0.0, self.config.temperature_noise_std_c)
        )
        current_measured = self._quantize(
            current_measured, float(self.config.current_quantization_a)
        )
        temperature_measured = self._quantize(
            temperature_measured, float(self.config.temperature_quantization_c)
        )
        self.o.motor_current_measured_a.write(current_measured, sim_time)
        self.o.temperature_measured_c.write(temperature_measured, sim_time)
        self.o.sample_time_s.write(float(sim_time), sim_time)
        self.o.valid.write(True, sim_time)


@dataclass
class EPSTelemetryConfig:
    """Regulated-bus and EPS telemetry accuracy."""

    sample_period_s: float = 0.5
    bus_voltage_v: float = 28.0
    voltage_noise_std_v: float = 0.02
    voltage_quantization_v: float = 0.01
    current_noise_std_a: float = 0.02
    current_quantization_a: float = 0.01
    soc_noise_std: float = 0.001
    soc_quantization: float = 0.001
    rng_seed: int = 307


@dataclass
class NodeEPSAcquisitionInputs:
    solar_power_true_w: InputPort[float] = input_port(float)
    load_power_true_w: InputPort[float] = input_port(float)
    state_of_charge_true: InputPort[float] = input_port(float)
    sun_direction_body: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(3,)
    )
    sun_sensor_signals: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(8,)
    )
    sun_sensor_valid: InputPort[bool] = input_port(bool)
    load_shed: InputPort[bool] = input_port(bool)


@dataclass(frozen=True)
class EPSAcquisitionPacket:
    time_s: float
    solar_power_w: float
    load_power_w: float
    state_of_charge: float
    sun_direction_body: tuple
    sun_sensor_signals: tuple
    sun_sensor_valid: bool
    load_shed: bool

    def valid(self):
        try:
            return bool(np.isfinite((self.time_s, self.solar_power_w, self.load_power_w,
                                     self.state_of_charge)).all()
                and self.time_s >= 0 and min(self.solar_power_w, self.load_power_w) >= 0
                and 0 <= self.state_of_charge <= 1
                and np.asarray(self.sun_direction_body).shape == (3,)
                and np.asarray(self.sun_sensor_signals).shape == (8,)
                and np.isfinite(self.sun_direction_body).all()
                and np.isfinite(self.sun_sensor_signals).all()
                and type(self.sun_sensor_valid) is bool and type(self.load_shed) is bool)
        except (TypeError, ValueError):
            return False


@dataclass
class NodeEPSAcquisitionOutputs:
    packet: OutputPort[EPSAcquisitionPacket] = output_port(EPSAcquisitionPacket)


class NodeEPSAcquisition(Node[NodeEPSAcquisitionInputs, NodeEPSAcquisitionOutputs,
                              EmptySpec, EPSTelemetryConfig]):
    """Latch a coherent physical snapshot; delivery owns the noisy sensor stream."""

    Inputs, Outputs, Config = NodeEPSAcquisitionInputs, NodeEPSAcquisitionOutputs, EPSTelemetryConfig

    def __init__(self, config=None, **kwargs):
        cfg = config or EPSTelemetryConfig()
        super().__init__(config=cfg, sample_period=cfg.sample_period_s, **kwargs)

    def initialize(self):
        if not np.isfinite(self.config.sample_period_s) or self.config.sample_period_s <= 0:
            raise ValueError("EPS acquisition period must be positive and finite")
        self.o.packet.write(None, 0.)

    def update(self, sim_time):
        samples = [port.read() for port in self.iter_input_ports()]
        try:
            ages = np.asarray([sim_time-sample.time for sample in samples])
            # Resource power/energy must be from this completed plant tick;
            # CSS/commands may be held for at most one acquisition period.
            if (not np.isfinite(sim_time) or not np.isfinite(ages).all()
                    or (ages < -1e-9).any() or (np.abs(ages[:3]) > 1e-9).any()
                    or (ages[3:] > self.config.sample_period_s+1e-9).any()
                    or any(sample.value is None for sample in samples)):
                raise ValueError("Invalid or incoherent EPS acquisition")
            values = [sample.value for sample in samples]
            packet = EPSAcquisitionPacket(float(sim_time), *(to_float(v) for v in values[:3]),
                tuple(to_numpy(values[3]).tolist()), tuple(to_numpy(values[4]).tolist()),
                to_bool(values[5]), to_bool(values[6]))
            if not packet.valid():
                raise ValueError("Nonfinite or invalid physical EPS packet")
        except (TypeError, ValueError):
            packet = None
        self.o.packet.write(packet, sim_time)


@dataclass
class NodeEPSTelemetryInputs:
    packet: InputPort[EPSAcquisitionPacket] = input_port(EPSAcquisitionPacket)


@dataclass
class NodeEPSTelemetryOutputs:
    bus_voltage_measured_v: OutputPort[float] = output_port(float)
    solar_array_current_measured_a: OutputPort[float] = output_port(float)
    battery_current_measured_a: OutputPort[float] = output_port(float)
    state_of_charge_estimate: OutputPort[float] = output_port(float)
    sun_direction_body_sampled: OutputPort[np.ndarray] = output_port(
        np.ndarray, dtype=float, shape=(3,)
    )
    sun_sensor_signals_sampled: OutputPort[np.ndarray] = output_port(
        np.ndarray, dtype=float, shape=(8,)
    )
    sun_sensor_valid_sampled: OutputPort[bool] = output_port(bool)
    load_shed_sampled: OutputPort[bool] = output_port(bool)
    sample_time_s: OutputPort[float] = output_port(float)
    valid: OutputPort[bool] = output_port(bool)


class NodeEPSTelemetry(
    NodeDifferential[
        np.ndarray,
        NodeEPSTelemetryInputs,
        NodeEPSTelemetryOutputs,
        EmptySpec,
        EPSTelemetryConfig,
    ]
):
    """Deliver the previous completed acquisition, with explicit one-sample delay.

    No same-step dependency on acquisition: its ordinary dependencies place it
    after resource updates, while this stateful delivery breaks the feedback loop.
    Packet age is checked against the configured cadence, not the physics step.
    """

    Inputs = NodeEPSTelemetryInputs
    Outputs = NodeEPSTelemetryOutputs
    Config = EPSTelemetryConfig

    def __init__(self, config: EPSTelemetryConfig | None = None, **kwargs):
        cfg = config or EPSTelemetryConfig()
        super().__init__(
            np.zeros(1, dtype=float),
            config=cfg,
            sample_period=cfg.sample_period_s,
            **kwargs,
        )

    def initialize(self) -> None:
        cfg = self.config
        limits = (cfg.sample_period_s, cfg.bus_voltage_v, cfg.voltage_noise_std_v,
                  cfg.voltage_quantization_v, cfg.current_noise_std_a,
                  cfg.current_quantization_a, cfg.soc_noise_std, cfg.soc_quantization)
        if not np.isfinite(limits).all() or min(limits[:2]) <= 0 or min(limits[2:]) < 0:
            raise ValueError("Invalid EPS cadence or sensor calibration")
        self._rng = np.random.default_rng(self.config.rng_seed)
        self._last_acquisition_time = -np.inf
        self._write_invalid(0.0)

    @staticmethod
    def _quantize(value: float, quantum: float) -> float:
        return value if quantum <= 0.0 else round(value / quantum) * quantum

    def update(self, sim_time: float) -> None:
        sample = self.i.packet.read()
        packet = sample.value
        if (not isinstance(packet, EPSAcquisitionPacket) or not packet.valid()
                or not np.isfinite((sim_time, sample.time)).all()
                or abs(sample.time-packet.time_s) > 1e-9
                or abs(sim_time-packet.time_s-self.config.sample_period_s) > 1e-9
                or packet.time_s <= self._last_acquisition_time):
            self._write_invalid(sim_time)
            return
        self._last_acquisition_time = packet.time_s
        solar, load, soc = packet.solar_power_w, packet.load_power_w, packet.state_of_charge
        bus_voltage = float(self.config.bus_voltage_v) + float(
            self._rng.normal(0.0, self.config.voltage_noise_std_v)
        )
        array_current = solar / max(float(self.config.bus_voltage_v), 1e-12)
        battery_current = (load - solar) / max(float(self.config.bus_voltage_v), 1e-12)
        array_current += float(self._rng.normal(0.0, self.config.current_noise_std_a))
        battery_current += float(self._rng.normal(0.0, self.config.current_noise_std_a))
        soc_estimate = soc + float(self._rng.normal(0.0, self.config.soc_noise_std))
        if not np.isfinite((bus_voltage, array_current, battery_current, soc_estimate)).all():
            self._write_invalid(sim_time)
            return
        self.o.bus_voltage_measured_v.write(
            self._quantize(bus_voltage, self.config.voltage_quantization_v),
            sim_time,
        )
        self.o.solar_array_current_measured_a.write(
            self._quantize(array_current, self.config.current_quantization_a),
            sim_time,
        )
        self.o.battery_current_measured_a.write(
            self._quantize(battery_current, self.config.current_quantization_a),
            sim_time,
        )
        self.o.state_of_charge_estimate.write(
            float(
                np.clip(
                    self._quantize(soc_estimate, self.config.soc_quantization),
                    0.0,
                    1.0,
                )
            ),
            sim_time,
        )
        self.o.sun_direction_body_sampled.write(
            np.asarray(packet.sun_direction_body, dtype=float), sim_time
        )
        self.o.sun_sensor_signals_sampled.write(
            np.asarray(packet.sun_sensor_signals, dtype=float), sim_time
        )
        self.o.sun_sensor_valid_sampled.write(packet.sun_sensor_valid, sim_time)
        self.o.load_shed_sampled.write(packet.load_shed, sim_time)
        self.o.sample_time_s.write(packet.time_s, sim_time)
        self.o.valid.write(True, sim_time)

    def _write_invalid(self, sim_time: float) -> None:
        self.o.bus_voltage_measured_v.write(0.0, sim_time)
        self.o.solar_array_current_measured_a.write(0.0, sim_time)
        self.o.battery_current_measured_a.write(0.0, sim_time)
        self.o.state_of_charge_estimate.write(0.0, sim_time)
        self.o.sun_direction_body_sampled.write(np.zeros(3), sim_time)
        self.o.sun_sensor_signals_sampled.write(np.zeros(8), sim_time)
        self.o.sun_sensor_valid_sampled.write(False, sim_time)
        self.o.load_shed_sampled.write(False, sim_time)
        self.o.sample_time_s.write(float(sim_time), sim_time)
        self.o.valid.write(False, sim_time)
