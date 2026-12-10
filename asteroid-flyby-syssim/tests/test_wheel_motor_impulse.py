"""Analytic motor impulse, distinct endpoint telemetry, and numerical invariance."""

from dataclasses import replace

import numpy as np
import pytest

from asteroid_flyby_syssim.nodes.rwa.reaction_wheel import ReactionWheelConfig
from asteroid_flyby_syssim.nodes.common import TETRAHEDRAL_WHEEL_AXES
from asteroid_flyby_syssim.nodes.rwa.reaction_wheel import NodeReactionWheel
from asteroid_flyby_syssim.nodes.rwa.wheel_dynamics import motor_lag_step


@pytest.mark.parametrize('step', [.5, .25, .125])
def test_held_command_impulse_is_exact_under_subdivision(step):
    cfg = replace(ReactionWheelConfig(), viscous_friction_nms=0., coulomb_friction_nm=0.)
    wheel = NodeReactionWheel(0, cfg, TETRAHEDRAL_WHEEL_AXES[0])
    wheel.initialize()
    wheel.reset_state(160.)
    exact_speed, exact_lag = 160., 0.
    for segment, command in enumerate((-.01080943, .00860275, -.12, .12)):
        wheel.i.tau_cmd.write(np.full(4, command), segment*.5)
        impulse = command*.5 + (exact_lag-command)*cfg.command_lag_tau_s*(1-np.exp(-.5/cfg.command_lag_tau_s))
        exact_speed += impulse/cfg.wheel_inertia_kgm2[0]
        exact_lag = command+(exact_lag-command)*np.exp(-.5/cfg.command_lag_tau_s)
        for index in range(round(.5/step)):
            before = float(wheel.state[0])
            wheel.update(segment*.5+(index+1)*step)
            np.testing.assert_allclose(wheel.o.tau_rw.read().value*step
                + cfg.wheel_inertia_kgm2[0]*(float(wheel.state[0])-before)*TETRAHEDRAL_WHEEL_AXES[0], 0., atol=1e-14)
        assert float(wheel.state[0]) == pytest.approx(exact_speed, abs=1e-11)
        assert float(wheel.o.motor_torque_demand_nm.read().value) == pytest.approx(exact_lag, abs=1e-14)


def test_endpoint_current_is_not_mean_impulse_and_fault_parameters_are_applied():
    cfg = replace(ReactionWheelConfig(), viscous_friction_nms=0., coulomb_friction_nm=0.)
    wheel = NodeReactionWheel(0, cfg, TETRAHEDRAL_WHEEL_AXES[0])
    wheel.initialize()
    wheel.p.torque_effectiveness.set(.5)
    wheel.p.torque_bias_nm.set(.02)
    wheel.p.command_lag_scale.set(2.)
    wheel.i.tau_cmd.write(np.full(4, .1), 0.)
    wheel.update(.5)
    end, mean = motor_lag_step(.07, 0., .5, .1)
    assert float(wheel.o.motor_torque_demand_nm.read().value) == pytest.approx(end)
    assert float(wheel.o.wheel_torque.read().value) == pytest.approx(mean)
    assert end > mean
    before = float(wheel.state[0])
    wheel.i.enabled_wheels.write(np.zeros(4, dtype=bool), .5)
    wheel.update(1.)
    assert float(wheel.state[0]) == before
    assert float(wheel.o.motor_torque_demand_nm.read().value) == 0.
    wheel.i.enabled_wheels.write(np.ones(4, dtype=bool), 1.)
    wheel.update(1.5)
    assert float(wheel.o.motor_torque_demand_nm.read().value) == pytest.approx(end)


def test_zero_lag_short_steps_and_disabled_drive_have_explicit_limits():
    assert motor_lag_step(.1, -.1, .5, 0.) == (.1, .1)
    assert motor_lag_step(.1, -.1, 0., .05) == (-.1, -.1)
    assert motor_lag_step(.1, -.1, .5, .05, enabled=False) == (0., 0.)
    np.testing.assert_allclose(motor_lag_step(.1, -.1, 1e-16, .05), [-.1, -.1], atol=1e-15)
    for args in ((np.nan, 0., .5, .05), (.1, 0., -.5, .05), (.1, 0., .5, -.05)):
        with pytest.raises(ValueError):
            motor_lag_step(*args)


def test_speed_limit_retains_finite_momentum_balance():
    cfg = replace(ReactionWheelConfig(), command_lag_tau_s=0., viscous_friction_nms=0., coulomb_friction_nm=0.)
    wheel = NodeReactionWheel(0, cfg, TETRAHEDRAL_WHEEL_AXES[0])
    wheel.initialize()
    limit = min(cfg.wheel_speed_max_rads[0], cfg.momentum_max_nms[0]/cfg.wheel_inertia_kgm2[0])
    wheel.reset_state(limit-.01)
    wheel.i.tau_cmd.write(np.full(4, .12), 0.)
    wheel.update(.5)
    assert float(wheel.state[0]) == pytest.approx(limit)
    assert bool(wheel.o.saturated.read().value)
    np.testing.assert_allclose(wheel.o.tau_rw.read().value*.5
        + cfg.wheel_inertia_kgm2[0]*.01*TETRAHEDRAL_WHEEL_AXES[0], 0., atol=1e-14)
