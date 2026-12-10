"""Measured-momentum redundancy and conservative readiness qualification."""

import numpy as np
import pytest
from asteroid_flyby_syssim.nodes.common import TETRAHEDRAL_WHEEL_AXES, to_numpy
from asteroid_flyby_syssim.nodes.rwa.encoder_reconstruction import NodeEncoderReconstruction


def _node():
    node = NodeEncoderReconstruction(0.003, (70.0, 60.0, 45.0), 600.0)
    node.initialize()
    return node


def _sample(node, time, speeds=(10.0, 20.0, 30.0, 40.0), rate=(0.0, 0.0, 0.0), mask=(False,) * 4):
    node.i.q_est.write(np.array([1.0, 0.0, 0.0, 0.0]), time)
    node.i.w_est.write(np.asarray(rate), time)
    node.i.reconstruct_encoders.write(np.asarray(mask, dtype=bool), time)
    for i, speed in enumerate(speeds):
        getattr(node.i, f"wheel_speed_{i}").write(np.asarray([speed]), time)
    node.update(time)


def _calibrated():
    node = _node()
    for i in range(20):
        _sample(node, i * 0.5)
    assert node.o.ready.read().value
    return node


def test_missing_encoder_reconstruction_accounts_for_coast_momentum():
    node = _calibrated()
    # Wheel 0 coasts from 10 to 9 rad/s; the bus takes up the lost momentum.
    rate = 0.003 * to_numpy(TETRAHEDRAL_WHEEL_AXES[0]) / [70.0, 60.0, 45.0]
    _sample(node, 10.0, (700.0, 20.0, 30.0, 40.0), rate, (True, False, False, False))
    assert node.o.valid.read().value
    assert float(node.o.wheel_speed_0.read().value[0]) == pytest.approx(9.0)
    np.testing.assert_allclose(node.o.speed_margin_rad_s.read().value, [0.0685 / 0.003, 0, 0, 0])
    assert "truth" not in " ".join(p.attr_name for p in node.iter_input_ports())


def test_reference_is_frozen_before_delayed_diagnosis():
    node = _calibrated()
    reference = node._reference.copy()
    _sample(node, 10.0, (700.0, 20.0, 30.0, 40.0))
    np.testing.assert_array_equal(node._reference, reference)
    _sample(node, 10.5, (700.0, 20.0, 30.0, 40.0), mask=(True, False, False, False))
    assert float(node.o.wheel_speed_0.read().value[0]) == pytest.approx(10.0)


def test_missing_reference_multiple_encoders_and_stale_measurements_fail_closed():
    node = _node()
    _sample(node, 0.0, mask=(True, False, False, False))
    assert not node.o.valid.read().value
    node = _calibrated()
    _sample(node, 10.0, mask=(True, True, False, False))
    assert not node.o.valid.read().value
    _sample(node, 10.5)
    node.update(13.0)
    assert not node.o.valid.read().value


def test_orthogonal_momentum_inconsistency_invalidates_reconstruction():
    node = _calibrated()
    _sample(node, 10.0, rate=(0.1, 0.0, 0.0), mask=(True, False, False, False))
    assert not node.o.valid.read().value


def test_repeated_packet_cannot_establish_startup_reference():
    node = _node()
    for _ in range(20):
        _sample(node, 0.0)
    assert not node.o.ready.read().value


@pytest.mark.parametrize("value", [0.0, -1.0, float("nan"), float("inf")])
def test_invalid_reconstruction_allowance_rejected(value):
    with pytest.raises(ValueError):
        NodeEncoderReconstruction(0.003, (70, 60, 45), 600.0, momentum_error_bound_nms=value)
