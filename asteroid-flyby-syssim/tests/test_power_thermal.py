"""Tests for wheel electrothermal physics and measured EPS telemetry."""

import numpy as np
import pytest
from asteroid_flyby_syssim.nodes.resources.power_thermal import EPSTelemetryConfig, NodeEPSTelemetry, NodeWheelElectroThermal, NodeWheelHousekeepingSensor, WheelElectroThermalConfig, WheelHousekeepingConfig
from asteroid_flyby_syssim.nodes.resources.safe_mode import NodeSurvivalResources, SurvivalResourcesConfig
from asteroid_flyby_syssim.nodes.common import to_bool, to_float
from asteroid_flyby_syssim.nodes.resources.power_thermal import EPSAcquisitionPacket


def test_wheel_electrothermal_accounts_for_stall_current_and_heating():
    config = WheelElectroThermalConfig(
        torque_constant_nm_per_a=0.04,
        winding_resistance_ohm=1.5,
        electronics_idle_power_w=2.0,
    )
    node = NodeWheelElectroThermal(0, config, name="wheel_electrothermal")
    node.initialize()
    for sim_time in (0.0, 100.0):
        node.i.motor_torque_demand_nm.write(0.08, sim_time)
        node.i.friction_torque_nm.write(0.0, sim_time)
        node.i.omega.write(np.array([0.0]), sim_time)
        node.i.enabled_wheels.write(np.ones(4, dtype=bool), sim_time)
        node.update(sim_time)

    assert np.isclose(to_float(node.o.motor_current_a.read().value), 2.0)
    assert np.isclose(to_float(node.o.electrical_power_w.read().value), 8.0)
    assert to_float(node.o.temperature_c.read().value) > 20.0


def test_wheel_housekeeping_is_a_separate_measurement_boundary():
    node = NodeWheelHousekeepingSensor(
        0,
        WheelHousekeepingConfig(
            current_noise_std_a=0.0,
            current_quantization_a=0.0,
            temperature_noise_std_c=0.0,
            temperature_quantization_c=0.0,
        ),
        name="wheel_housekeeping",
    )
    node.initialize()
    node.i.motor_current_true_a.write(1.25, 2.0)
    node.i.temperature_true_c.write(31.0, 2.0)
    node.update(2.0)

    assert to_bool(node.o.valid.read().value)
    assert to_float(node.o.motor_current_measured_a.read().value) == 1.25
    assert to_float(node.o.temperature_measured_c.read().value) == 31.0
    assert to_float(node.o.sample_time_s.read().value) == 2.0


def test_eps_telemetry_reports_physical_current_sign_convention():
    node = NodeEPSTelemetry(
        EPSTelemetryConfig(
            voltage_noise_std_v=0.0,
            voltage_quantization_v=0.0,
            current_noise_std_a=0.0,
            current_quantization_a=0.0,
            soc_noise_std=0.0,
            soc_quantization=0.0,
        ),
        name="eps_telemetry",
    )
    node.initialize()
    node.i.packet.write(EPSAcquisitionPacket(0., 280., 100., .8,
        (0., 0., 1.), (1.,)*8, True, False), 0.)
    node.update(.5)

    assert to_bool(node.o.valid.read().value)
    assert np.isclose(
        to_float(node.o.solar_array_current_measured_a.read().value), 10.0
    )
    assert np.isclose(
        to_float(node.o.battery_current_measured_a.read().value), -180.0 / 28.0
    )


def test_survival_resources_add_wheel_power_and_thermal_redline():
    node = NodeSurvivalResources(
        config=SurvivalResourcesConfig(
            solar_array_power_1au_w=400.0,
            nominal_load_w=100.0,
            survival_load_w=50.0,
        )
    )
    node.initialize()
    node.i.q.write(np.array([1.0, 0.0, 0.0, 0.0]), 0.0)
    node.i.sun_direction_i.write(np.array([0.0, 0.0, 1.0]), 0.0)
    node.i.solar_flux_scale.write(1.0, 0.0)
    node.i.illumination_fraction.write(1.0, 0.0)
    node.i.load_shed_request.write(False, 0.0)
    for index in range(4):
        getattr(node.i, f"wheel_power_{index}").write(2.5, 0.0)
        getattr(node.i, f"wheel_overtemperature_{index}").write(index == 2, 0.0)
    node.update(0.0)

    assert np.isclose(to_float(node.o.load_power_w.read().value), 110.0)
    assert not to_bool(node.o.wheel_thermal_safe.read().value)
    assert not to_bool(node.o.survival_ready.read().value)


@pytest.mark.parametrize(
    "torque,speed,enabled",
    [
        (0.08, 100.0, True),
        (-0.08, 100.0, True),
        (0.08, 0.0, True),
        (0.08, 100.0, False),
    ],
)
def test_nonregenerative_power_balance_includes_local_braking_heat(
    torque, speed, enabled
):
    node = NodeWheelElectroThermal(0)
    node.initialize()
    node.i.motor_torque_demand_nm.write(torque, 0.0)
    node.i.friction_torque_nm.write(0.01, 0.0)
    node.i.omega.write(np.array([speed]), 0.0)
    node.i.enabled_wheels.write(np.full(4, enabled), 0.0)
    node.update(0.0)
    mechanical_power = (torque if enabled else 0.0) * speed - 0.01 * speed
    assert (
        node.o.electrical_power_w.read().value - node.o.heat_dissipation_w.read().value
        == pytest.approx(mechanical_power)
    )
    if torque < 0 and speed > 0:
        assert node.o.heat_dissipation_w.read().value == pytest.approx(17.0)
