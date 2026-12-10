"""Tests for encoder feedback and measured wheel-momentum reconstruction."""

import numpy as np

from asteroid_flyby_syssim.faults import (
    WheelEncoderBiasFault,
    WheelEncoderIntermittentBiasFault,
)
from asteroid_flyby_syssim.flyby_sim import FlybyRunConfig, build_flyby_system
from asteroid_flyby_syssim.nodes.rwa.wheel_encoder import NodeWheelEncoder, NodeWheelMomentumEstimator, WheelEncoderConfig
from asteroid_flyby_syssim.nodes.common import TETRAHEDRAL_WHEEL_AXES
from asteroid_flyby_syssim.nodes.common import to_numpy
from syssim.core import NodeSystem


def test_encoder_and_momentum_estimator_reconstruct_nominal_wheel_momentum():
    encoder = NodeWheelEncoder(
        0,
        WheelEncoderConfig(
            white_noise_std_rad_s=0.0,
            quantization_rad_s=0.0,
        ),
        name="wheel_encoder_0",
    )
    encoder.initialize()
    encoder.i.omega_true.write(np.array([25.0]), 0.0)
    encoder.update(0.0)

    inertia = 0.003
    estimator = NodeWheelMomentumEstimator(inertia, name="momentum")
    for index in range(4):
        speed = encoder.o.omega_measured.read().value if index == 0 else np.zeros(1)
        getattr(estimator.i, f"wheel_speed_{index}").write(speed, 0.0)
    estimator.update(0.0)

    expected = inertia * 25.0 * to_numpy(TETRAHEDRAL_WHEEL_AXES[0])
    assert np.allclose(to_numpy(estimator.o.h_rw.read().value), expected)


def test_encoder_bias_changes_feedback_without_changing_true_speed():
    encoder = NodeWheelEncoder(
        0,
        WheelEncoderConfig(
            white_noise_std_rad_s=0.0,
            quantization_rad_s=0.0,
        ),
        name="wheel_encoder_0",
    )
    system = NodeSystem()
    system.add_node(encoder)
    fault = WheelEncoderBiasFault(
        system, wheel_idx=0, bias_rad_s=50.0, start_time_s=0.0
    )
    system.add_faults(fault)
    encoder.i.omega_true.write(np.array([10.0]), 0.0)

    system.step(0.5)

    assert to_numpy(encoder.i.omega_true.read().value)[0] == 10.0
    assert to_numpy(encoder.o.omega_measured.read().value)[0] == 60.0

    encoder.i.omega_true.write(np.array([20.0]), 0.5)
    system.step(0.5)

    assert to_numpy(encoder.o.omega_measured.read().value)[0] == 70.0


def test_intermittent_encoder_bias_mutates_only_active_pulses():
    encoder = NodeWheelEncoder(
        0,
        WheelEncoderConfig(
            white_noise_std_rad_s=0.0,
            quantization_rad_s=0.0,
        ),
        name="wheel_encoder_0",
    )
    system = NodeSystem()
    system.add_node(encoder)
    system.add_faults(
        WheelEncoderIntermittentBiasFault(
            system,
            wheel_idx=0,
            bias_rad_s=50.0,
            start_time_s=0.5,
            period_s=2.0,
            duty_cycle=0.25,
        )
    )

    measured = []
    for index in range(5):
        encoder.i.omega_true.write(np.array([10.0]), index * 0.5)
        system.step(0.5)
        measured.append(to_numpy(encoder.o.omega_measured.read().value)[0])

    assert measured == [60.0, 10.0, 10.0, 10.0, 60.0]


def test_flyby_controller_uses_measured_but_plant_uses_true_momentum(tmp_path):
    cfg = FlybyRunConfig()
    cfg.output.output_dir = str(tmp_path)
    system, _ = build_flyby_system(cfg)

    controller = system.get_node("controller")
    attitude = system.get_node("attitude")
    feedback = system.get_node("wheel_momentum_estimator")

    assert controller.i.h_rw.source.full_name == "wheel_momentum_estimator.h_rw"
    assert attitude.i.h_rw_body.source.full_name == "aggregator.h_rw_total"
    for index in range(4):
        source = getattr(feedback.i, f"wheel_speed_{index}").source
        assert source.full_name == f"wheel_encoder_{index}.omega_measured"
