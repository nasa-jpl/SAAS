"""Temporal injection boundaries, burst timing and friction buildup/recovery."""

import numpy as np
import pytest
from asteroid_flyby_syssim.faults import (
    WheelDwellFrictionFault,
    WheelEncoderBurstBiasFault,
    apply_fault_scenario,
)
from asteroid_flyby_syssim.faults.scenarios import FaultScenarioParameters
from asteroid_flyby_syssim.flyby_sim import FlybyRunConfig, build_flyby_system
from syssim.core import FaultContext


@pytest.fixture
def system(tmp_path):
    cfg = FlybyRunConfig()
    cfg.output.output_dir = str(tmp_path)
    return build_flyby_system(cfg)[0]


def _evaluate(system, fault, time):
    return fault.evaluate(FaultContext(system, fault, time, fault.targets))


def test_bursts_reproduce_reset_and_do_not_depend_on_polling_cadence(system):
    fault = WheelEncoderBurstBiasFault(system, start_time_s=10, seed=41)

    def trace(step):
        fault.initialize()
        return {
            round(t, 6): _evaluate(system, fault, t) for t in np.arange(0, 100, step)
        }

    coarse = trace(0.5)
    assert coarse == trace(0.5)
    fine = trace(0.125)
    assert all(active == fine[t] for t, active in coarse.items())
    assert not any(active for t, active in coarse.items() if t < 10)
    assert any(coarse.values()) and not all(coarse.values())
    other = WheelEncoderBurstBiasFault(system, start_time_s=10, seed=42)
    other.initialize()
    assert any(_evaluate(system, other, t) != active for t, active in coarse.items())


def test_burst_bias_mutates_only_encoder_and_respects_duration(system):
    fault = WheelEncoderBurstBiasFault(
        system,
        start_time_s=10,
        duration_s=2,
        burst_duration_s=(3, 3),
    )
    fault.initialize()
    encoder = system.get_node("wheel_encoder_0")
    wheel = system.get_node("wheel_0")
    wheel.o.omega.write(np.array([2.0]), 10)
    encoder.o.omega_measured.write(np.array([2.0]), 10)
    assert _evaluate(system, fault, 10)
    fault.mutate(FaultContext(system, fault, 10, fault.targets))
    assert encoder.o.omega_measured.read().value[0] == 52
    assert wheel.o.omega.read().value[0] == 2
    assert not _evaluate(system, fault, 12)


def test_dwell_friction_has_buildup_hysteresis_and_recovery(system):
    fault = WheelDwellFrictionFault(system, start_time_s=0)
    fault.initialize()
    wheel = system.get_node("wheel_0")
    for t in (0, 60):
        wheel.o.omega.write(np.array([2.0]), t)
        assert _evaluate(system, fault, t)
        fault.mutate(FaultContext(system, fault, t, fault.targets))
    peak = 1 - np.exp(-1)
    assert fault.degradation == pytest.approx(peak)
    assert wheel.p.friction_scale.value == pytest.approx(1 + 4 * peak)
    for t, speed in ((90, 10), (120, 0)):
        wheel.o.omega.write(np.array([speed]), t)
        _evaluate(system, fault, t)
        assert fault.degradation == pytest.approx(peak)
    wheel.o.omega.write(np.array([-20.0]), 150)
    _evaluate(system, fault, 150)
    assert fault.degradation == pytest.approx(peak * np.exp(-1))
    fault.initialize()
    assert fault.degradation == 0 and fault.scale == 1
    assert wheel.p.friction_scale.value == 1


def test_dwell_parameter_is_restored_when_fault_duration_ends(system):
    fault = WheelDwellFrictionFault(system, start_time_s=0, duration_s=120)
    fault.initialize()
    wheel = system.get_node("wheel_0")
    for t in (0, 60):
        wheel.o.omega.write(np.array([2.0]), t)
        _evaluate(system, fault, t)
        fault.mutate(FaultContext(system, fault, t, fault.targets))
    assert wheel.p.friction_scale.value > 1
    assert not _evaluate(system, fault, 120)
    assert wheel.p.friction_scale.value == 1


@pytest.mark.parametrize(
    "scenario", ["wheel_encoder_burst_bias", "wheel_dwell_friction"]
)
def test_temporal_scenarios_are_gated_by_true_anomaly(system, scenario):
    (fault,) = apply_fault_scenario(
        system,
        scenario,
        parameters=FaultScenarioParameters(start_true_anomaly_deg=-15),
    )
    fault.initialize()
    phase = system.get_node("mission_phase")
    phase.o.true_anomaly_deg.write(-16.0, 100)
    assert not _evaluate(system, fault, 100)
    phase.o.true_anomaly_deg.write(-15.0, 200)
    assert _evaluate(system, fault, 200)
    assert fault._child.schedule.start_time_s == 200


@pytest.mark.parametrize(
    "kwargs",
    [
        {"burst_duration_s": (0, 1)},
        {"quiet_duration_s": (3, 1)},
        {"cluster_end_probability": 2},
        {"phase_s": -1},
    ],
)
def test_invalid_burst_parameters_rejected(system, kwargs):
    with pytest.raises(ValueError):
        WheelEncoderBurstBiasFault(system, **kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_scale": 0.5},
        {"low_speed_rad_s": 20},
        {"buildup_time_s": 0},
        {"recovery_time_s": float("nan")},
    ],
)
def test_invalid_dwell_parameters_rejected(system, kwargs):
    with pytest.raises(ValueError):
        WheelDwellFrictionFault(system, **kwargs)
