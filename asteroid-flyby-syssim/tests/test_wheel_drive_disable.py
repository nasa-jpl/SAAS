"""Drive isolation removes motor power without deleting rotor momentum."""

from dataclasses import replace

import numpy as np
import pytest
from asteroid_flyby_syssim.nodes.rwa.reaction_wheel import ReactionWheelConfig
from asteroid_flyby_syssim.nodes.common import TETRAHEDRAL_WHEEL_AXES, to_numpy
from asteroid_flyby_syssim.nodes.resources.power_thermal import NodeWheelElectroThermal
from asteroid_flyby_syssim.nodes.rwa.reaction_wheel import NodeReactionWheel


def _wheel(index=0, friction=True):
    config = replace(
        ReactionWheelConfig(),
        command_lag_tau_s=1.0,
        viscous_friction_nms=1e-5 if friction else 0.0,
        coulomb_friction_nm=2e-5 if friction else 0.0,
    )
    wheel = NodeReactionWheel(index, config, TETRAHEDRAL_WHEEL_AXES[index])
    wheel.initialize()
    wheel.reset_state(omega_rads=10.0)
    wheel.i.tau_cmd.write(np.full(4, 0.1), 0.0)
    return wheel, config


@pytest.mark.parametrize("index", range(4))
def test_disable_blocks_bias_and_lag_but_preserves_stored_momentum(index):
    wheel, config = _wheel(index, friction=False)
    wheel.update(0.5)
    assert float(wheel.o.motor_torque_demand_nm.read().value) > 0.0
    speed_before = to_numpy(wheel.o.omega.read().value).copy()
    momentum_before = to_numpy(wheel.o.h_rw.read().value).copy()
    wheel.p.torque_bias_nm.set(0.12)
    mask = np.ones(4, dtype=bool)
    mask[index] = False
    wheel.i.enabled_wheels.write(mask, 0.5)

    wheel.update(1.0)

    assert float(wheel.o.motor_torque_demand_nm.read().value) == 0.0
    assert float(wheel.o.wheel_torque.read().value) == 0.0
    np.testing.assert_array_equal(to_numpy(wheel.o.omega.read().value), speed_before)
    np.testing.assert_array_equal(to_numpy(wheel.o.h_rw.read().value), momentum_before)
    # Re-enabling starts from zero drive lag, not the pre-isolation torque.
    wheel.i.enabled_wheels.write(np.ones(4, dtype=bool), 1.0)
    wheel.update(1.5)
    expected = (1 - np.exp(-0.5 / config.command_lag_tau_s)) * config.torque_max_nm[0]
    assert float(wheel.o.motor_torque_demand_nm.read().value) == pytest.approx(expected)


def test_disabled_rotor_coasts_with_conserved_wheel_bus_momentum():
    wheel, config = _wheel()
    wheel.i.enabled_wheels.write(np.zeros(4, dtype=bool), 0.0)
    inertia = config.wheel_inertia_kgm2[0]
    axis = to_numpy(TETRAHEDRAL_WHEEL_AXES[0])
    initial_momentum = inertia * 10.0 * axis
    thermal = NodeWheelElectroThermal(0)
    thermal.initialize()
    wheel.o.motor_torque_demand_nm >> thermal.i.motor_torque_demand_nm
    wheel.o.friction_torque_nm >> thermal.i.friction_torque_nm
    wheel.o.omega >> thermal.i.omega

    wheel.update(0.5)

    speed = float(wheel.o.omega.read().value[0])
    friction = (
        config.viscous_friction_nms * speed
        + config.coulomb_friction_nm * np.tanh(speed / 0.01)
    )
    assert speed == pytest.approx(10.0 - friction * 0.5 / inertia)
    assert speed > 0.0
    np.testing.assert_allclose(
        to_numpy(wheel.o.tau_rw.read().value) * 0.5
        + to_numpy(wheel.o.h_rw.read().value)
        - initial_momentum,
        np.zeros(3),
        atol=1e-15,
    )

    thermal.i.enabled_wheels.write(np.zeros(4, dtype=bool), 0.5)
    thermal.update(0.5)
    assert thermal.o.motor_current_a.read().value == 0.0
    assert thermal.o.electrical_power_w.read().value == 0.0
    assert thermal.o.heat_dissipation_w.read().value > 0.0


def test_seizure_still_transfers_momentum_with_drive_disabled():
    wheel, config = _wheel(friction=False)
    wheel.p.locked_speed_rads.set(0.0)
    wheel.i.enabled_wheels.write(np.zeros(4, dtype=bool), 0.0)

    wheel.update(0.5)

    assert float(wheel.o.omega.read().value[0]) == 0.0
    assert float(wheel.o.motor_torque_demand_nm.read().value) == 0.0
    np.testing.assert_allclose(
        to_numpy(wheel.o.tau_rw.read().value) * 0.5,
        config.wheel_inertia_kgm2[0] * 10.0 * to_numpy(TETRAHEDRAL_WHEEL_AXES[0]),
    )
