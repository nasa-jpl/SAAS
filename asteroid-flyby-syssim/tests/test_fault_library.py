"""Tests for the intentionally small wheel/encoder fault library."""

import numpy as np
import pytest
from asteroid_flyby_syssim.faults import (
    WheelEncoderBiasFault,
    WheelEncoderIntermittentBiasFault,
    WheelLossOfEffectivenessFault,
    apply_fault_scenario,
    list_fault_scenarios,
)
from asteroid_flyby_syssim.faults.scenarios import (
    DEFAULT_SCENARIO_START_TRUE_ANOMALY_DEG,
    FaultScenarioParameters,
)
from asteroid_flyby_syssim.nodes.rwa.reaction_wheel import ReactionWheelConfig
from asteroid_flyby_syssim.flyby_sim import FlybyRunConfig, build_flyby_system
from asteroid_flyby_syssim.nodes.rwa.reaction_wheel import NodeReactionWheel


def test_fault_scenario_registry_contains_only_wheels_and_encoders():
    assert list_fault_scenarios() == (
        "none",
        "wheel_loss_of_effectiveness",
        "wheel_friction_or_stall",
        "wheel_intermittent_torque",
        "wheel_encoder_bias",
        "wheel_actuator_encoder_compound",
        "wheel_rapid_double_failure",
        "wheel_encoder_intermittent_bias",
        "wheel_encoder_burst_bias",
        "wheel_dwell_friction",
    )


def test_wheel_and_encoder_faults_resolve_distinct_boundaries(tmp_path):
    cfg = FlybyRunConfig()
    cfg.output.output_dir = str(tmp_path)
    system, _ = build_flyby_system(cfg)

    wheel = WheelLossOfEffectivenessFault(system, wheel_idx=0)
    encoder = WheelEncoderBiasFault(system, wheel_idx=0)

    assert [target.full_name for target in wheel.targets] == [
        "wheel_0.torque_effectiveness"
    ]
    assert [target.full_name for target in encoder.targets] == [
        "wheel_encoder_0.omega_measured"
    ]


def test_reaction_wheel_effectiveness_parameter_reduces_torque():
    cfg = ReactionWheelConfig(
        command_lag_tau_s=1e-6,
        viscous_friction_nms=0.0,
        coulomb_friction_nm=0.0,
    )
    wheel = NodeReactionWheel(0, cfg, np.array([1.0, 0.0, 0.0]), name="wheel")
    wheel.initialize()
    wheel.i.tau_cmd.write(np.array([0.1]), 0.0)
    wheel.p.torque_effectiveness.set(0.0)

    wheel.update(0.1)

    assert wheel.o.wheel_torque.read().value == 0.0


def test_apply_fault_scenario_registers_one_requested_component(tmp_path):
    cfg = FlybyRunConfig()
    cfg.output.output_dir = str(tmp_path)
    system, _ = build_flyby_system(cfg)

    faults = apply_fault_scenario(
        system,
        "wheel_encoder_bias",
        parameters=FaultScenarioParameters(wheel_idx=2),
    )

    assert [fault.name for fault in faults] == ["wheel_2_encoder_bias"]
    assert [fault.name for fault in system.get_faults()] == ["wheel_2_encoder_bias"]
    assert (
        faults[0].schedule.start_true_anomaly_deg
        == DEFAULT_SCENARIO_START_TRUE_ANOMALY_DEG
    )


def test_compound_and_rapid_double_scenarios_register_expected_components(tmp_path):
    cfg = FlybyRunConfig()
    cfg.output.output_dir = str(tmp_path)
    compound_system, _ = build_flyby_system(cfg)
    double_system, _ = build_flyby_system(cfg)

    compound = apply_fault_scenario(
        compound_system,
        "wheel_actuator_encoder_compound",
        parameters=FaultScenarioParameters(wheel_idx=2),
    )
    double = apply_fault_scenario(
        double_system,
        "wheel_rapid_double_failure",
        parameters=FaultScenarioParameters(
            start_true_anomaly_deg=-12.0,
            wheel_idx=2,
            secondary_wheel_idx=3,
            secondary_fault_anomaly_offset_deg=0.02,
        ),
    )

    assert [fault.name for fault in compound] == [
        "wheel_2_friction_or_stall",
        "wheel_2_encoder_bias",
    ]
    assert [fault.name for fault in double] == [
        "wheel_2_loss_of_effectiveness",
        "wheel_3_loss_of_effectiveness",
    ]
    assert [fault.schedule.start_true_anomaly_deg for fault in double] == [
        -12.0,
        -11.98,
    ]


def test_intermittent_encoder_bias_is_active_for_one_default_di_slice(tmp_path):
    cfg = FlybyRunConfig()
    cfg.output.output_dir = str(tmp_path)
    system, _ = build_flyby_system(cfg)
    fault = WheelEncoderIntermittentBiasFault(
        system,
        start_time_s=10.0,
    )

    assert fault.schedule.active_at(10.0)
    assert not fault.schedule.active_at(10.5)
    assert not fault.schedule.active_at(11.5)
    assert fault.schedule.active_at(12.0)


def test_rapid_double_failure_requires_distinct_wheels(tmp_path):
    cfg = FlybyRunConfig()
    cfg.output.output_dir = str(tmp_path)
    system, _ = build_flyby_system(cfg)

    with pytest.raises(ValueError, match="must differ"):
        apply_fault_scenario(
            system,
            "wheel_rapid_double_failure",
            parameters=FaultScenarioParameters(
                wheel_idx=1,
                secondary_wheel_idx=1,
            ),
        )


def test_unknown_fault_scenario_is_rejected(tmp_path):
    cfg = FlybyRunConfig()
    cfg.output.output_dir = str(tmp_path)
    system, _ = build_flyby_system(cfg)

    with pytest.raises(ValueError, match="Unknown fault scenario"):
        apply_fault_scenario(system, "camera_dead_region")
