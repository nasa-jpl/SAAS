"""Physical, temporal and evidence-boundary checks for the small RWA study."""

from dataclasses import asdict, replace
from itertools import product
import json

import numpy as np
import pytest
import torch
from syssim.core import NodeSystem

pytest.importorskip("scallopy", reason="Install the optional study dependencies to run RWA study tests")

from asteroid_flyby_syssim.nodes.rwa.thermal_pair import NodeThermalWheelPair
from asteroid_flyby_syssim.study.rwa.diagnosis import (
    ResidualCalibration, calibrate_residuals, diagnose, threshold_status,
)
from asteroid_flyby_syssim.study.rwa.experiment import run_feasibility, smoke_config
from asteroid_flyby_syssim.study.rwa.confirm import run_confirmation
from asteroid_flyby_syssim.study.rwa.logic import (
    CONSISTENT, ISOLATED, UNRESOLVED, UNAVAILABLE,
    RecoveryPolicy, TemporalMonitor, minimum_change_loss, task_success,
)
from asteroid_flyby_syssim.study.rwa.simulation import (
    CHANNELS, EpisodeParameters, StudyConfig, simulate_batch,
)


@pytest.fixture(scope="module")
def representative():
    """Share four deterministic physical trajectories across substantive checks."""
    return simulate_batch(4, 7, fixed=True)


def test_momentum_conservation_and_unpowered_coasting():
    """Disabling a drive must retain momentum and exchange drag torque with the body."""
    system = NodeSystem()
    plant = system.add_node(NodeThermalWheelPair((1, 2), name="pair"))
    system.initialize(.1)
    plant.state[..., 2] = .03
    initial = 5. * plant.state[..., 1] + plant.state[..., 2:4].sum(axis=-1)
    for step in range(20):
        plant.i.torque.write(np.zeros((1, 2, 2)), step * .1)
        system.step()
        total = 5. * plant.state[..., 1] + plant.state[..., 2:4].sum(axis=-1)
        np.testing.assert_allclose(total, initial, atol=1.e-14)
    assert np.all((plant.state[..., 2] > 0.) & (plant.state[..., 2] < .03))
    assert np.all(plant.state[..., 1] > 0.)


def test_persistent_damage_and_physical_action_contrasts(representative):
    """A cleared heat pulse can leave damage, while a brief pulse needs no transfer."""
    b = representative
    np.testing.assert_array_equal(b.success, [[False, True], [True, True], [False, True], [True, True]])
    assert b.truth[0, 120, 0, 4] < 25.
    assert b.truth[0, 120, 0, 8] > .9
    assert b.truth[0, 180, 0, 8] >= b.truth[0, 60, 0, 8]
    assert b.truth[1, :, :, 8].max() == 0.
    np.testing.assert_allclose(b.truth[..., 1] * 5. + b.truth[..., 2:4].sum(axis=-1), 0., atol=1.e-13)


def test_batch_single_and_paired_prefix_equivalence(representative):
    """Vectorization and candidate branching must not change the observation prefix."""
    b = representative
    p = EpisodeParameters(**{name: value[:1] for name, value in asdict(b.parameters).items()})
    single = simulate_batch(seed=7, parameters=p)
    np.testing.assert_array_equal(single.observations[0], b.observations[0])
    np.testing.assert_array_equal(b.observations[:, :121, 0], b.observations[:, :121, 1])
    np.testing.assert_array_equal(b.truth[:, :121, 0], b.truth[:, :121, 1])
    assert np.any(b.truth[:, 121:, 0] != b.truth[:, 121:, 1])


def test_integration_converges_and_transfer_has_a_real_interruption():
    """A smaller dt preserves outcomes, and the specified interruption changes motion."""
    coarse = simulate_batch(fixed=True, noise=False)
    fine = simulate_batch(fixed=True, noise=False, config=replace(StudyConfig(), dt=.05))
    instantaneous = simulate_batch(fixed=True, noise=False, config=replace(StudyConfig(), transfer_delay=0.))
    np.testing.assert_array_equal(coarse.success, fine.success)
    np.testing.assert_allclose(coarse.metrics["peak_error_deg"], fine.metrics["peak_error_deg"], atol=.08)
    assert np.all(coarse.metrics["peak_error_deg"][:, 1] > instantaneous.metrics["peak_error_deg"][:, 1])


def test_speed_activated_damage_depends_on_speed_and_not_the_decision_clock():
    """Latent damage adds drag during an early fast spin, but not during slow motion."""
    plant = NodeThermalWheelPair((1, 2), starvation_speed=55.)
    plant.state[..., 8] = 1.
    plant.state[:, 0, 2] = .003 * 40.
    plant.state[:, 1, 2] = .003 * 70.
    activation = plant.degradation_activation()
    assert activation[0, 0, 0] == 0. and activation[0, 1, 0] > .7
    before = plant.state[..., 2].copy()
    plant.i.torque.write(np.zeros((1, 2, 2)), 0.)
    plant.update(.1)  # Well before the study's 120 s decision or thermal event.
    loss = (before - plant.state[..., 2]) / before
    assert loss[0, 1] > 100. * loss[0, 0]
    np.testing.assert_allclose(5. * plant.state[..., 1] + plant.state[..., 2:4].sum(axis=-1), before)


def test_speed_activated_cascade_is_latent_then_changes_task_outcome():
    """Mechanical evidence can be nominal during the prefix despite a later loss of capability."""
    cfg = replace(StudyConfig(), friction_regime="speed_activated")
    b = simulate_batch(4, 73, config=cfg, fixed=True)
    fine = simulate_batch(4, 73, config=replace(cfg, dt=.05), fixed=True)
    h = b.prefix()
    calibration = calibrate_residuals(h, [False, True, False, True], [False, False, False, True])
    evidence = diagnose(h, calibration)
    assert evidence.status.tolist() == [CONSISTENT, CONSISTENT, ISOLATED, CONSISTENT]
    assert b.truth[0, 120, 0, 8] > .9 and b.truth[0, 120, 0, 4] < 25.
    assert np.abs(b.truth[0, :121, 0, 2] / .003 - b.truth[0, :121, 0, 1]).max() < 55.
    np.testing.assert_array_equal(b.success, [[False, True], [True, True], [False, True], [True, True]])
    np.testing.assert_array_equal(b.success, fine.success)
    np.testing.assert_allclose(b.metrics["peak_error_deg"], fine.metrics["peak_error_deg"], atol=.08)
    np.testing.assert_array_equal(b.observations[:, :121, 0], b.observations[:, :121, 1])
    assert evidence.temporal["hot_then_cooled"][0, -1]
    assert not evidence.temporal["impaired"][0].any()
    stronger_task = simulate_batch(4, 73, config=replace(cfg, task_amplitude=.18), fixed=True)
    np.testing.assert_array_equal(h, stronger_task.prefix())
    assert stronger_task.metrics["peak_error_deg"][0, 0] > b.metrics["peak_error_deg"][0, 0]


def test_truth_boundary_and_interval_clock(representative):
    """Inference receives only observable channels and a correctly aligned 1 s prefix."""
    b = representative
    before = b.prefix()
    changed = replace(b, truth=np.full_like(b.truth, 999.))
    np.testing.assert_array_equal(before, changed.prefix())
    assert len(CHANNELS) == before.shape[-1]
    assert not any(word in " ".join(CHANNELS) for word in ("damage", "bearing", "family", "onset"))
    assert before.shape[1] == 121
    assert np.isnan(before[:, 0, 11:]).all() and np.isfinite(before[:, 1:]).all()
    assert np.all(before[:, 120, 9:11] == b.observations[:, 120, 0, 9:11])


def test_finite_outcome_operators_match_enumerated_semantics():
    """Closed F/G windows must agree with explicit finite traces, including endpoints."""
    cfg = replace(StudyConfig(), dt=1., duration=85., decision=80., settle_time=2., transfer_delay=0.)
    clock = np.arange(80., 86.)
    words = np.array(list(product((False, True), repeat=6)))
    error = np.where(words[:, :, None], 0., np.deg2rad(2.))
    expected = [any(all(word[k:]) for k in range(3)) for word in words]
    np.testing.assert_array_equal(task_success(clock, error, np.zeros_like(error), cfg)[:, 0], expected)
    with pytest.raises(ValueError, match="entire"):
        task_success(clock[:-1], error[:, :-1], np.zeros_like(error[:, :-1]), cfg)
    bad = np.zeros((1, 6, 1))
    bad[0, 0, 0] = np.deg2rad(11.)
    assert not task_success(clock, bad, np.zeros_like(bad), cfg).any()
    with pytest.raises(ValueError, match="nonempty"):
        task_success([], bad[:, :0], bad[:, :0], cfg)


def test_temporal_order_missing_samples_and_retained_suspicion():
    """Hot/cool history is context; only informative confirmation establishes impairment."""
    monitor = TemporalMonitor()
    housing = np.full((3, 30), 20.)
    housing[:, 0:3] = 40.
    raw = np.full((3, 30), CONSISTENT)
    raw[:, 0] = UNRESOLVED
    informative = np.ones_like(raw, dtype=bool)
    raw[0, 13:16] = ISOLATED
    informative[0, 16:] = False
    housing[1, 21] = np.nan
    informative[2] = False
    status, facts = monitor.evaluate(housing, raw, informative)
    assert facts["hot_then_cooled"][0, 12]
    assert not facts["cooled"][0, 11]
    assert not facts["cooled"][1, -1]  # Only eight samples after the missing tick.
    assert status.tolist() == [ISOLATED, CONSISTENT, UNRESOLVED]
    informative[0, 25:] = True
    assert monitor.evaluate(housing, raw, informative)[0][0] == CONSISTENT
    # Cooling before an isolated hot endpoint cannot assert hot-then-cooled.
    reversed_history = np.full((1, 15), 20.)
    reversed_history[:, -1] = 40.
    _, reversed_facts = monitor.evaluate(reversed_history, raw[:1, :15], informative[:1, :15])
    assert not reversed_facts["hot_then_cooled"].any()


def test_canonical_isolation_coverage_and_cached_thresholds(representative):
    """Cached threshold curves must match real rescaled constraint-suspension searches."""
    h = representative.prefix()
    calibration = calibrate_residuals(h, [False, True, False, True], [False, False, False, True])
    monitor = TemporalMonitor()
    evidence = diagnose(h, calibration, monitor=monitor)
    assert evidence.status.tolist() == [ISOLATED, CONSISTENT, ISOLATED, CONSISTENT]
    assert np.all(evidence.raw_status[:, 0] == UNRESOLVED)
    assert evidence.coverage[:, 1:].all() and not evidence.coverage[:, 0].any()
    for factor in (.5, 8.):
        scaled = ResidualCalibration(calibration.wheel * factor, calibration.thermal * factor)
        actual = diagnose(h, scaled, monitor=monitor)
        np.testing.assert_array_equal(threshold_status(h, evidence, factor, monitor=monitor), actual.status)
    missing = h[:1].copy()
    missing[:, 20] = np.nan
    assert diagnose(missing, calibration, monitor=monitor).raw_status[0, 20] == UNRESOLVED


def test_shared_policy_exclusive_worlds_inhibits_and_finite_gradients():
    """The same rules support absent sources, cannot violate inhibits, and backpropagate."""
    policy = RecoveryPolicy()
    worlds = torch.tensor([[.7, .3, 0.], [0., 0., 1.], [0., 0., 1.], [.7, .3, 0.]], requires_grad=True)
    values = policy(worlds, [CONSISTENT, ISOLATED, UNRESOLVED, UNAVAILABLE])
    torch.testing.assert_close(values[:, 1], torch.tensor([.3, 1., 1., .3]))
    torch.testing.assert_close(values.sum(dim=1), torch.ones(4))
    for kwargs in ({"backup": False}, {"permitted": False}):
        torch.testing.assert_close(policy(worlds, [ISOLATED] * 4, **kwargs)[:, 1], torch.zeros(4))
    targets = torch.tensor([[0., 1.], [0., 1.], [0., 1.], [1., 1.]])
    minimum_change_loss(values, targets).backward()
    assert torch.isfinite(worlds.grad).all() and worlds.grad.abs().sum() > 0
    with pytest.raises(ValueError, match="feasibility gate"):
        minimum_change_loss(values, torch.zeros_like(targets))


def test_repeated_temporal_witnesses_cannot_amplify_neural_support():
    """A longer qualifying prefix must not multiply the same uncertain hypothesis."""
    monitor, policy = TemporalMonitor(), RecoveryPolicy()
    statuses = []
    for ticks in (15, 60):
        housing = np.full((1, ticks), 20.)
        housing[:, :3] = 40.
        status, facts = monitor.evaluate(housing, np.zeros_like(housing, dtype=int), np.ones_like(housing, dtype=bool))
        assert facts["hot_then_cooled"][0, -1]
        statuses.append(status[0])
    answer = policy(torch.tensor([[.7, .3, 0.], [.7, .3, 0.]]), statuses)
    torch.testing.assert_close(answer, torch.tensor([[.7, .3], [.7, .3]]))


def test_end_to_end_small_run_writes_reviewable_products(tmp_path):
    """Exercise generation, diagnosis, training, held-out evaluation and artifact links."""
    output = tmp_path / "rwa"
    cfg = replace(smoke_config(), train_episodes=8, validation_episodes=4, test_episodes=4,
                  stress_episodes=4, updates=3)
    results = run_feasibility(output_dir=output, seed=11, config=cfg)
    expected = ("REPORT.md", "config.json", "results.json", "calibration.json", "physical_gate.json",
                "trajectories.png", "learning_and_tradeoffs.png", "gru_0.pt", "test.npz",
                "test_evidence.npz", "test_predictions_0.npz")
    assert all((output / name).stat().st_size > 0 for name in expected)
    assert json.loads((output / "physical_gate.json").read_text())["no_successful_action"]["test"] == 0
    assert set(results["sets"]) == {"test", "bearing_lag", "double_pulse"}
    assert set(results["sets"]["test"]["seeds"][0]["thresholds"]) == {"B", "C"}
    assert all(point["threshold"] < 1. for point in results["test_threshold_curves"]["B/0"])
    frozen = run_confirmation(output, tmp_path / "fresh", seed=883, episodes=4)
    assert frozen["seeds"][0]["thresholds"] == results["sets"]["test"]["seeds"][0]["thresholds"]
    assert (tmp_path / "fresh" / "predictions_0.npz").is_file()
