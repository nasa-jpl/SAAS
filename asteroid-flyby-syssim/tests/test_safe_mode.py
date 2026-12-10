import numpy as np
from asteroid_flyby_syssim.nodes.resources.safe_mode import CoarseSunSensorConfig, NodeCoarseSunSensor, NodeSunEnvironment, NodeSunSafeGuidance, NodeSurvivalResources, SunEnvironmentConfig, SurvivalResourcesConfig
from asteroid_flyby_syssim.nodes.common import (
    quat_apply_wxyz,
    to_bool,
    to_float,
    to_numpy,
)


def test_sun_environment_detects_asteroid_eclipse():
    node = NodeSunEnvironment(
        config=SunEnvironmentConfig(
            sun_direction_i=(1.0, 0.0, 0.0),
            solar_distance_au=2.0,
            occulting_radius_m=1.0,
        )
    )
    node.i.position.write(np.array([-2.0, 0.0, 0.0]), 0.0)
    node.update(0.0)

    assert to_bool(node.o.in_eclipse.read().value)
    assert to_float(node.o.illumination_fraction.read().value) == 0.0
    assert np.isclose(to_float(node.o.solar_flux_scale.read().value), 0.25)
    assert np.isclose(to_float(node.o.eclipse_clearance_m.read().value), -1.0)


def test_coarse_sun_sensor_recovers_body_sun_heading():
    node = NodeCoarseSunSensor(
        config=CoarseSunSensorConfig(
            field_of_view_deg=89.0,
            signal_threshold=0.01,
            noise_std=0.0,
            bias_std=0.0,
        )
    )
    node.initialize()
    expected = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
    node.i.q.write(np.array([1.0, 0.0, 0.0, 0.0]), 0.0)
    node.i.sun_direction_i.write(expected, 0.0)
    node.i.solar_flux_scale.write(1.0, 0.0)
    node.i.illumination_fraction.write(1.0, 0.0)
    node.update(0.0)

    assert to_bool(node.o.valid.read().value)
    assert int(node.o.active_sensor_count.read().value) == 4
    assert np.allclose(
        to_numpy(node.o.sun_direction_body.read().value), expected, atol=1e-9
    )
    assert to_float(node.o.residual_rms.read().value) < 1e-9


def test_coarse_sun_sensor_retains_two_sensor_symmetry_plane_coverage():
    node = NodeCoarseSunSensor(
        config=CoarseSunSensorConfig(noise_std=0.0, bias_std=0.0)
    )
    node.initialize()
    expected = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    node.i.q.write(np.array([1.0, 0.0, 0.0, 0.0]), 0.0)
    node.i.sun_direction_i.write(expected, 0.0)
    node.i.solar_flux_scale.write(1.0 / 2.77**2, 0.0)
    node.i.illumination_fraction.write(1.0, 0.0)
    node.update(0.0)

    assert int(node.o.active_sensor_count.read().value) == 2
    assert to_bool(node.o.valid.read().value)
    assert np.allclose(
        to_numpy(node.o.sun_direction_body.read().value), expected, atol=1e-9
    )


def test_survival_resources_integrate_power_and_report_margin():
    node = NodeSurvivalResources(
        config=SurvivalResourcesConfig(
            solar_array_power_1au_w=400.0,
            battery_capacity_wh=1000.0,
            initial_state_of_charge=0.5,
            nominal_load_w=100.0,
            survival_load_w=50.0,
        )
    )
    node.initialize()
    for sim_time in (0.0, 3600.0):
        node.i.q.write(np.array([1.0, 0.0, 0.0, 0.0]), sim_time)
        node.i.sun_direction_i.write(np.array([0.0, 0.0, 1.0]), sim_time)
        node.i.solar_flux_scale.write(1.0, sim_time)
        node.i.illumination_fraction.write(1.0, sim_time)
        node.i.load_shed_request.write(False, sim_time)
        node.update(sim_time)

    assert np.isclose(to_float(node.o.solar_power_w.read().value), 400.0)
    assert np.isclose(to_float(node.o.stored_energy_wh.read().value), 800.0)
    assert np.isclose(to_float(node.o.state_of_charge.read().value), 0.8)
    assert to_bool(node.o.thermal_attitude_safe.read().value)
    assert to_bool(node.o.survival_ready.read().value)


def test_survival_resource_generation_cap_creates_controlled_power_cases():
    node = NodeSurvivalResources(
        config=SurvivalResourcesConfig(
            solar_array_power_1au_w=400.0,
            nominal_load_w=100.0,
            survival_load_w=70.0,
        )
    )
    node.initialize()
    node.p.generation_cap_w.set(40.0)
    node.i.q.write(np.array([1.0, 0.0, 0.0, 0.0]), 0.0)
    node.i.sun_direction_i.write(np.array([0.0, 0.0, 1.0]), 0.0)
    node.i.solar_flux_scale.write(1.0, 0.0)
    node.i.illumination_fraction.write(1.0, 0.0)
    node.i.load_shed_request.write(False, 0.0)
    node.update(0.0)

    assert to_float(node.o.generation_cap_w.read().value) == 40.0
    assert to_float(node.o.solar_power_w.read().value) == 40.0
    assert to_float(node.o.survival_net_power_w.read().value) == -30.0


def test_sun_safe_guidance_aligns_panel_without_selecting_it():
    node = NodeSunSafeGuidance()
    node.i.q.write(np.array([1.0, 0.0, 0.0, 0.0]), 0.0)
    node.i.angular_velocity.write(np.zeros(3), 0.0)
    node.i.sun_direction_body.write(np.array([1.0, 0.0, 0.0]), 0.0)
    node.i.sun_sensor_valid.write(True, 0.0)
    node.update(0.0)

    q_cmd = node.o.q_cmd.read().value
    assert to_bool(node.o.command_valid.read().value)
    assert np.allclose(
        to_numpy(quat_apply_wxyz(q_cmd, [0.0, 0.0, 1.0])), [1.0, 0.0, 0.0], atol=1e-9
    )
