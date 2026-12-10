"""Physical flyby wiring and separation of sensor estimates from plant truth."""

import subprocess
import sys

import numpy as np

from asteroid_flyby_syssim.flyby_sim import FlybyRunConfig, build_flyby_system
from test_mitsuba_camera import sphere


def test_subsystem_imports_do_not_load_full_flyby_or_render_backends():
    """Small experiments can import their physics without constructing a mission."""
    subprocess.run([sys.executable, '-B', '-c', '''
import sys
from asteroid_flyby_syssim.nodes.rwa.reaction_wheel import NodeReactionWheel, ReactionWheelConfig
from asteroid_flyby_syssim.nodes.resources.power_thermal import NodeWheelElectroThermal
from asteroid_flyby_syssim.nodes.imaging.measurement import CameraCalibration
assert not {'asteroid_flyby_syssim.flyby_sim', 'mitsuba', 'pyshtools', 'scallopy'} & sys.modules.keys()
'''], check=True)


def test_physical_graph_uses_measurements_and_nominal_commands(monkeypatch):
    """The onboard graph sees calibrated images and telemetry; scoring sees truth."""
    mesh = sphere()
    monkeypatch.setattr('asteroid_flyby_syssim.nodes.imaging.assets.load_shape',
                        lambda *args, **kwargs: mesh.asset)
    cfg = FlybyRunConfig()
    cfg.optical.starfield = False
    cfg.optical.spin_period_s = 10000.
    cfg.optical.spin_phase_deg = 33.
    cfg.optical.shape_model_path = 'plant-only-test-mesh'
    system, _ = build_flyby_system(cfg)
    node = system.get_node
    assert not hasattr(node('opnav').processor.sensor, 'shape_model_path')
    assert not hasattr(node('opnav').processor.sensor, 'spin_period_s')
    assert node('optical_camera').config.shape_model_path == 'plant-only-test-mesh'
    assert node('science_return').i.truth.source is node('optical_camera').o.truth
    assert node('coarse_fine_guidance').i.estimate.source is node('opnav').o.estimate
    assert node('pointing_router').i.mode.source is node('nominal_sequence').o.mode
    assert node('science_return').i.payload_enabled.source is node('nominal_sequence').o.payload_enabled
    assert node('survival_resources').i.load_shed_request.source is node('nominal_sequence').o.load_shed
    assert node('controller').i.h_rw.source is node('wheel_momentum_estimator').o.h_rw
    assert node('attitude').i.h_rw_body.source is node('aggregator').o.h_rw_total
    for i in range(4):
        assert getattr(node('allocator').i, f'wheel_speed_{i}').source is node(f'wheel_encoder_{i}').o.omega_measured
        assert getattr(node('nominal_sequence').i, f'wheel_temperature_{i}').source is node(f'wheel_housekeeping_{i}').o.temperature_measured_c
    for name in ('opnav', 'coarse_fine_guidance', 'nominal_sequence', 'controller', 'allocator'):
        assert not any(port.source is not None and port.source.node.name in
                       {'attitude', 'translational', 'wheel_0', 'recorder'}
                       for port in node(name).iter_input_ports())
    assert not {'constraint_suspension_di', 'safe_mode_manager', 'vision_observation', 'visual_di'} & {n.name for n in system.nodes}
    system.initialize(dt=.5)
    system.step()
    np.testing.assert_allclose(node('allocator').o.enabled_wheels_applied.read().value, cfg.rwa.enabled_wheels)
