"""Tests for wheel-availability-aware torque allocation."""

import numpy as np
import torch

from asteroid_flyby_syssim.nodes.rwa.reaction_wheel import ReactionWheelConfig
from asteroid_flyby_syssim.nodes.rwa.reaction_wheel import NodeReactionWheel, NodeTorqueAllocator
from asteroid_flyby_syssim.nodes.common import TETRAHEDRAL_WHEEL_AXES
from asteroid_flyby_syssim.nodes.common import to_numpy


def _allocate(command, enabled, speeds=None, **kwargs):
    allocator = NodeTorqueAllocator(name="allocator", **kwargs)
    allocator.i.tau_cmd_body.write(command, 0.0)
    allocator.i.enabled_wheels.write(np.asarray(enabled, dtype=bool), 0.0)
    for index, speed in enumerate(np.zeros(4) if speeds is None else speeds):
        getattr(allocator.i, f"wheel_speed_{index}").write(
            np.asarray([speed]), 0.0
        )
    allocator.update(0.0)
    return allocator.o.tau_cmd_wheel.read().value


def test_one_disabled_tetrahedral_wheel_retains_full_control_authority():
    command = np.array([0.03, -0.02, 0.01])
    enabled = np.array([False, True, True, True])
    wheel_command = to_numpy(_allocate(command, enabled))
    achieved = -to_numpy(TETRAHEDRAL_WHEEL_AXES).T @ wheel_command

    assert wheel_command[0] == 0.0
    assert np.allclose(achieved, command, atol=1e-10)


def test_multiple_disabled_wheels_produce_best_available_subspace_projection():
    command = np.array([0.03, -0.02, 0.01])
    enabled = np.array([False, False, True, True])
    wheel_command = to_numpy(_allocate(command, enabled))
    active_axes = to_numpy(TETRAHEDRAL_WHEEL_AXES)[enabled].T
    achieved = -active_axes @ wheel_command[enabled]
    expected = active_axes @ np.linalg.pinv(active_axes) @ command

    assert np.all(wheel_command[~enabled] == 0.0)
    assert np.allclose(achieved, expected, atol=1e-10)


def test_enabled_wheel_allocation_remains_differentiable_in_command():
    command = torch.tensor([0.03, -0.02, 0.01], dtype=torch.float64, requires_grad=True)
    wheel_command = _allocate(command, [True, False, True, True])
    wheel_command.square().sum().backward()

    assert command.grad is not None
    assert torch.all(torch.isfinite(command.grad))


def test_allocator_recomputes_when_enabled_mask_changes():
    allocator = NodeTorqueAllocator(name="allocator")
    allocator.i.tau_cmd_body.write(np.array([0.03, -0.02, 0.01]), 0.0)
    allocator.i.enabled_wheels.write(np.array([True, True, True, True]), 0.0)
    allocator.update(0.0)
    allocator.i.enabled_wheels.write(np.array([False, True, True, True]), 1.0)
    allocator.update(1.0)

    assert to_numpy(allocator.o.tau_cmd_wheel.read().value)[0] == 0.0


def test_null_space_allocation_reduces_redundant_momentum_without_body_torque_error():
    command = np.array([0.03, -0.02, 0.01])
    wheel_command = to_numpy(
        _allocate(
            command,
            [True] * 4,
            speeds=[100.0] * 4,
            wheel_inertia_kgm2=0.01,
            torque_max_nm=1.0,
            momentum_balance_gain_s_inv=0.1,
        )
    )
    achieved = -to_numpy(TETRAHEDRAL_WHEEL_AXES).T @ wheel_command

    assert np.allclose(achieved, command, atol=1e-10)
    assert np.dot(np.ones(4), wheel_command) < 0.0


def test_wheel_clamps_at_momentum_limit_and_accepts_only_inward_motion():
    cfg = ReactionWheelConfig()
    wheel = NodeReactionWheel(
        0, cfg, np.array([1.0, 0.0, 0.0]), name="wheel"
    )
    limit = min(
        cfg.wheel_speed_max_rads[0],
        cfg.momentum_max_nms[0] / cfg.wheel_inertia_kgm2[0],
    )
    wheel.initialize()
    wheel.reset_state(limit - 1.0)
    wheel.i.tau_cmd.write(np.array([cfg.torque_max_nm[0]]), 0.5)
    wheel.update(0.5)

    assert np.isclose(to_numpy(wheel.o.omega.read().value)[0], limit)
    assert wheel.o.saturated.read().value is True
    assert np.isclose(float(wheel.o.momentum_fraction.read().value), 1.0)

    wheel.i.tau_cmd.write(np.array([cfg.torque_max_nm[0]]), 1.0)
    wheel.update(1.0)
    assert np.isclose(to_numpy(wheel.o.omega.read().value)[0], limit)
    assert np.isclose(float(wheel.o.wheel_torque.read().value), 0.0)

    wheel.i.tau_cmd.write(np.array([-cfg.torque_max_nm[0]]), 1.5)
    wheel.update(1.5)
    assert to_numpy(wheel.o.omega.read().value)[0] < limit
    assert wheel.o.saturated.read().value is False
