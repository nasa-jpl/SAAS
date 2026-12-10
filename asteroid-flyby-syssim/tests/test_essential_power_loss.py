"""Essential-bus loss is a physical energy shortfall, not an FDIR redline.

Small synthetic capacities make analytic boundary tests short; production
resource parameters are not changed. No graph-level termination is tested here.
"""

from dataclasses import replace

import numpy as np
import pytest

from asteroid_flyby_syssim.nodes.common import to_float
from asteroid_flyby_syssim.nodes.resources.safe_mode import NodeSurvivalResources, SurvivalResourcesConfig


def node_for(*, energy_wh=1., solar_w=0., **changes):
    config = SurvivalResourcesConfig(battery_capacity_wh=10., initial_state_of_charge=energy_wh/10.,
        solar_array_power_1au_w=solar_w, nominal_load_w=62., survival_load_w=62.)
    node = NodeSurvivalResources(config=replace(config, **changes))
    node.initialize()
    return node


def step(node, time, *, illumination=1., shed=False, hot=False, sun=(0., 0., 1.), wheel_w=0.):
    node.i.q.write(np.array([1., 0., 0., 0.]), time)
    node.i.sun_direction_i.write(np.asarray(sun), time)
    node.i.solar_flux_scale.write(1., time)
    node.i.illumination_fraction.write(illumination, time)
    node.i.load_shed_request.write(shed, time)
    for i in range(4):
        getattr(node.i, f'wheel_power_{i}').write(wheel_w, time)
        getattr(node.i, f'wheel_overtemperature_{i}').write(hot, time)
    node.update(time)


def event(node):
    return (node.o.essential_power_lost.read().value,
            node.o.essential_power_loss_time_s.read().value,
            node.o.unserved_essential_energy_wh.read().value)


def test_exact_energy_budget_boundary_is_not_loss_but_next_positive_step_is():
    node = node_for(energy_wh=1., solar_w=2.)  # Essential deficit: 60 W.
    step(node, 0.)
    step(node, 60.)
    assert event(node) == (False, -1., 0.)
    assert to_float(node.o.stored_energy_wh.read().value) == 0.
    step(node, 61.5)
    assert event(node) == (True, 61.5, .025)


def test_shortfall_uses_pre_step_energy_not_already_depleted_ledger():
    node = node_for(energy_wh=.5, solar_w=2.)
    step(node, 0.)
    step(node, 60.)
    assert event(node) == (True, 60., .5)
    assert to_float(node.o.stored_energy_wh.read().value) == 0.


def test_only_relative_machine_roundoff_is_ignored_not_a_fixed_energy_allowance():
    node = node_for(energy_wh=1., solar_w=2.)
    step(node, 0.)
    time = 60.*(1.+2.*np.finfo(float).eps)
    step(node, time)
    assert event(node) == (False, -1., 0.)
    step(node, time+1e-10)
    assert event(node)[0] and 0 < event(node)[2] < 1e-10
    tiny = node_for(energy_wh=0., nominal_load_w=1e-18, survival_load_w=1e-18)
    step(tiny, 0.)
    step(tiny, 1.)
    assert event(tiny) == (True, 1., 1e-18/3600.)


def test_generation_cap_and_eclipse_apply_before_essential_budget():
    node = node_for(energy_wh=0., solar_w=1000.)
    node.p.generation_cap_w.set(10.)
    step(node, 0.)
    step(node, 1.)
    assert event(node) == (True, 1., 52./3600.)
    step(node, 2., illumination=0.)
    assert event(node)[:2] == (True, 1.)
    assert event(node)[2] == pytest.approx((52.+62.)/3600., abs=1e-17)
    node.initialize()
    assert event(node) == (False, -1., 0.)


@pytest.mark.parametrize('solar', [62., 72., 1000.])
def test_empty_battery_with_sufficient_sunlight_remains_powered(solar):
    node = node_for(energy_wh=0., solar_w=solar)
    step(node, 0.)
    step(node, 3600.)
    assert event(node) == (False, -1., 0.)
    assert to_float(node.o.stored_energy_wh.read().value) == min(10., solar-62.)


def test_ideal_priority_excludes_discretionary_and_wheel_loads_but_not_prior_depletion():
    node = node_for(energy_wh=1., solar_w=0., nominal_load_w=200.)
    step(node, 0., wheel_w=50.)
    step(node, 10., wheel_w=50.)
    assert to_float(node.o.stored_energy_wh.read().value) == 0.
    assert event(node) == (False, -1., 0.)  # 1 Wh could have powered 62 W for this step.
    step(node, 11., shed=True)
    assert event(node)[:2] == (True, 11.)
    assert event(node)[2] == pytest.approx(62./3600.)


def test_safe_redlines_are_not_death_and_loss_latches_after_reillumination():
    node = node_for(energy_wh=.1, solar_w=1000.)
    step(node, 0., hot=True, sun=(1., 0., 0.))
    step(node, 1., hot=True, sun=(1., 0., 0.))
    assert not node.o.survival_ready.read().value
    assert not node.o.wheel_thermal_safe.read().value
    assert not node.o.thermal_attitude_safe.read().value
    assert to_float(node.o.state_of_charge.read().value) < node.config.minimum_survival_soc
    assert event(node) == (False, -1., 0.)
    step(node, 10., illumination=0.)
    lost = event(node)
    assert lost[0] and lost[1] == 10. and lost[2] > 0.
    step(node, 3600.)
    assert to_float(node.o.stored_energy_wh.read().value) == 10.
    assert event(node) == lost  # Restart is not modeled, even when charged again.


@pytest.mark.parametrize('dt', [1., .5, .25, .125])
def test_constant_essential_load_depletion_has_only_completed_step_time_quantization(dt):
    depleted_at_s = 2.3
    node = node_for(energy_wh=62.*depleted_at_s/3600.)
    step(node, 0.)
    for time in np.arange(dt, 4.+dt/2, dt):
        step(node, float(time))
    lost, reported, deficit_wh = event(node)
    assert lost and depleted_at_s < reported <= depleted_at_s+dt
    assert deficit_wh == pytest.approx(62.*(4.-depleted_at_s)/3600., abs=1e-15)


def test_zero_duration_repeated_timestamps_and_missing_initial_inputs_do_not_create_loss():
    node = node_for(energy_wh=0.)
    node.update(10.)  # Existing missing-input behavior: no interval executed.
    assert event(node) == (False, -1., 0.)
    step(node, 20.)  # First valid update also has dt=0.
    step(node, 20.)
    assert event(node) == (False, -1., 0.)
    step(node, 20.5)
    lost = event(node)
    step(node, 20.5)
    assert event(node) == lost


@pytest.mark.parametrize('bad', [np.nan, np.inf, -np.inf])
def test_nonfinite_energy_or_power_is_a_numerical_error_not_mission_loss(bad):
    node = node_for()
    step(node, 0.)
    with pytest.raises(ValueError, match='finite'):
        step(node, 1., illumination=bad)
    assert event(node) == (False, -1., 0.)
    assert node._last_time == 0. and to_float(node._stored_energy_wh) == 1.
    node._stored_energy_wh.fill_(bad)
    with pytest.raises(ValueError, match='finite'):
        step(node, 1.)
    assert event(node) == (False, -1., 0.)


@pytest.mark.parametrize('bad_time', [np.nan, np.inf, -np.inf, -1.])
def test_nonfinite_or_backward_time_does_not_modify_ledger(bad_time):
    node = node_for()
    step(node, 0.)
    with pytest.raises(ValueError, match='nondecreasing'):
        step(node, bad_time)
    assert node._last_time == 0. and to_float(node._stored_energy_wh) == 1.
    assert event(node) == (False, -1., 0.)


def test_default_capacity_and_loads_are_unchanged_and_ten_hour_dark_ledger_is_analytic():
    config = SurvivalResourcesConfig()
    assert (config.battery_capacity_wh, config.initial_state_of_charge,
            config.nominal_load_w, config.survival_load_w) == (1800., .8, 172., 62.)
    node = NodeSurvivalResources(config=config)
    node.initialize()
    step(node, 0., shed=True, illumination=0.)
    for time in np.arange(60., 36000.1, 60.):
        step(node, float(time), shed=True, illumination=0.)
    assert to_float(node.o.stored_energy_wh.read().value) == pytest.approx(1440.-620.)
    assert event(node) == (False, -1., 0.)
