"""Nominal phase sequencing, measured readiness, and fault override checks."""

import numpy as np
import pytest
from asteroid_flyby_syssim.flyby_sim import FlybyRunConfig, build_flyby_system
from asteroid_flyby_syssim.nodes.mission.mission_phase import MissionContextEstimate
from asteroid_flyby_syssim.nodes.attitude.pointing import (
    NodePointingRouter,
)
from asteroid_flyby_syssim.nodes.mission.nominal_sequence import NodeNominalSequence


def _sequence():
    cfg = FlybyRunConfig()
    node = NodeNominalSequence(
        resource_config=cfg.safe_mode.survival_resources,
        wheel_config=cfg.rwa,
        thermal_config=cfg.wheel_electrothermal,
    )
    node.initialize()
    return node


def _sample(node, t, phase, *, soc=0.8, temperature=25.0, speed=0.0, acquired=True):
    anomaly = [-90.0, -30.0, 0.0, 30.0, 90.0][phase]
    node.i.context.write(
        MissionContextEstimate(t, "test", phase, anomaly, 0.0, True), t
    )
    for port in (node.i.q_est, node.i.fine_q_cmd):
        port.write(np.array([1.0, 0.0, 0.0, 0.0]), t)
    for port in (node.i.w_est, node.i.fine_w_cmd):
        port.write(np.zeros(3), t)
    node.i.fine_acquired.write(acquired, t)
    node.i.state_of_charge.write(soc, t)
    node.i.eps_valid.write(True, t)
    node.i.eps_sample_time_s.write(t, t)
    for index in range(4):
        getattr(node.i, f"wheel_speed_{index}").write(np.array([speed]), t)
        getattr(node.i, f"wheel_temperature_{index}").write(temperature, t)
    node.update(t)


def test_five_phases_settle_before_science_and_cannot_rewind():
    node = _sequence()
    _sample(node, 0.0, 0)
    assert node.o.mode.read().value == "sun_cruise"
    assert node.o.load_shed.read().value
    _sample(node, 1.0, 1)
    assert node.o.mode.read().value == "fine_track"
    assert not node.o.payload_enabled.read().value
    _sample(node, 2.0, 2)
    assert not node.o.payload_enabled.read().value
    _sample(node, 12.0, 2)
    assert node.o.payload_enabled.read().value
    for phase in (3, 4, 2):
        _sample(node, 20.0 + phase, phase)
        assert node.o.mode.read().value == "sun_cruise"
        assert not node.o.payload_enabled.read().value
    assert node.o.phase_id.read().value == 4


@pytest.mark.parametrize(
    "bad", [{"soc": 0.21}, {"temperature": 65.0}, {"speed": 600.0}, {"acquired": False}]
)
def test_readiness_uses_measured_resource_and_pointing_limits(bad):
    node = _sequence()
    _sample(node, 0.0, 2)
    _sample(node, 11.0, 2, **bad)
    assert not node.o.encounter_ready.read().value
    assert not node.o.payload_enabled.read().value


def test_missing_or_stale_telemetry_cannot_enable_science():
    node = _sequence()
    _sample(node, 0.0, 2)
    _sample(node, 11.0, 2)
    assert node.o.encounter_ready.read().value
    node.update(20.0)
    assert not node.o.payload_enabled.read().value


def test_navigation_uncertainty_extends_science_without_reading_truth():
    node = _sequence()
    _sample(node, 0.0, 2)
    # The mean estimate has passed +10 deg, but its 3-sigma lower bound has not.
    node.i.context.write(
        MissionContextEstimate(1.0, "post_encounter", 3, 12.0, 0.0, True, 2.0), 1.0
    )
    node.update(1.0)
    assert node.o.phase_id.read().value == 2
    node.i.context.write(
        MissionContextEstimate(2.0, "post_encounter", 3, 17.0, 0.0, True, 2.0), 2.0
    )
    node.update(2.0)
    assert node.o.phase_id.read().value == 3


def test_router_bounds_slew_when_switching_between_sun_and_asteroid():
    router = NodePointingRouter(maximum_slew_rate_deg_s=0.2)
    router.initialize()
    router.i.q_est.write(np.array([1.0, 0.0, 0.0, 0.0]), 0.0)
    router.i.mode.write("sun_cruise", 0.0)
    router.i.sun_q_cmd.write(np.array([0.0, 0.0, 0.0, 1.0]), 0.0)
    router.update(0.0)
    router.update(1.0)
    q = np.asarray(router.o.q_cmd.read().value)
    assert np.rad2deg(2 * np.arccos(abs(q[0]))) == pytest.approx(0.2)


def test_nominal_sequence_graph_compiles_and_uses_estimated_phase(tmp_path):
    cfg = FlybyRunConfig()
    cfg.output.output_dir = str(tmp_path)
    system, _ = build_flyby_system(cfg)
    system.compile()
    node = next(n for n in system.nodes if n.name == "nominal_sequence")
    assert node.i.context.source.node.name == "mission_context"
    assert node.i.state_of_charge.source.node.name == "eps_telemetry"
    assert node.i.wheel_speed_0.source.node.name == "wheel_encoder_0"
    assert node.i.wheel_temperature_0.source.node.name == "wheel_housekeeping_0"
