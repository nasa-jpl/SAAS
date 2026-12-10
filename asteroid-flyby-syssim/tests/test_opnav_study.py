"""Focused physical, numerical, symbolic and learning-boundary validation."""
from dataclasses import replace
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from syssim.core import Node, NodeSystem
from asteroid_flyby_syssim.nodes.imaging.camera import CameraConfig, CameraParameters, MitsubaCamera
from asteroid_flyby_syssim.nodes.imaging.measurement import ImageFrame
from asteroid_flyby_syssim.nodes.imaging.opnav import ClassicalOpNav, OpNavConfig
from asteroid_flyby_syssim.nodes.imaging.reconfiguration import dark_moments
from asteroid_flyby_syssim.nodes.imaging.tracking import (reference, quaternion, TrackingPointing, TrackingState,
                                                       TrackingFilter, angles)
from asteroid_flyby_syssim.faults.detector import CameraDarkCurrentFault, CameraPhotosensitivityFault
from asteroid_flyby_syssim.study.opnav.simulation import Observations, StudyConfig, make_scene, Dataset, FORMAT
from asteroid_flyby_syssim.study.opnav.optimizer import Prediction, optimize_placement
from asteroid_flyby_syssim.study.opnav.logic import symbolic_histories, history_states, advance_tracker, WORLDS, HistoryPolicy, conditional_weights
from asteroid_flyby_syssim.study.opnav.recovery import forecast, ForecastEvaluator
from asteroid_flyby_syssim.study.opnav.diagnosis import diagnose, SpatialEvidence
from asteroid_flyby_syssim.study.opnav.learning import CapabilityEvidence, NeuralField, measured_features, fit_models


def observations():
    """Construct sensor-only context with no future or simulator truth attributes."""
    c = StudyConfig(); mean, variance = dark_moments(.05, .05, 4.)
    images = np.zeros((4, 96, 96), np.float32); images[:3, 36:60, 36:60] = 200.; images[3] = mean
    return Observations(images, np.tile([mean, variance], (5, 36, 1)), np.zeros((3, 2)), np.zeros(2),
        np.diag([1e-8, 1e-8, 1e-10, 1e-10]), np.zeros(4), np.array([47.5, 47.5]), np.full(3, 12.),
        np.full((3, 2), 47.5), np.ones(36), np.linspace(12., 14., 8), np.array([200., 102.7, 0., 0., 0.]),
        2.7+np.arange(1, 9)*10., 10., .1, 200., 14.)


class ParameterCamera(Node):
    """Minimal real parameter owner for scheduled fault lifecycle tests."""
    Parameters, Config = CameraParameters, CameraConfig

    def update(self, sim_time):
        """No renderer is required to exercise parameter faults."""
        pass


def test_fault_lifecycle_and_closed_shutter():
    """Faults use syssim targets, reset correctly, and distinguish dark/photo damage."""
    for fault_type, target, value, expected in [
        (CameraDarkCurrentFault, 'dark_current_map_e_s', 100., 100.05),
        (CameraPhotosensitivityFault, 'photosensitivity_map', .2, .2)]:
        camera = ParameterCamera(config=CameraConfig(width=12)); system = NodeSystem(); system.add_node(camera)
        fault = fault_type(camera, (1, 1, 10, 10), value, start_time_s=.2)
        system.add_faults(fault); system.initialize(.1); system.step(.1)
        assert getattr(camera.p, target).value is None
        system.step(.1); system.step(.1)
        assert getattr(camera.p, target).value[3, 3] == pytest.approx(expected)
        system.initialize(.1); system.step(.1)
        assert getattr(camera.p, target).value is None and not fault.active
    camera = MitsubaCamera.__new__(MitsubaCamera); camera.config = CameraConfig(width=128)
    args = dict(position=None, q_wxyz=None, velocity=None, angular_velocity=None, sun_direction=None, time_s=.1, shutter_open=False)
    normal, _ = camera.expose(**args)
    insensitive, _ = camera.expose(**args, photosensitivity_map=np.zeros((128, 128)))
    np.testing.assert_array_equal(normal.image_e, insensitive.image_e)
    hot, _ = camera.expose(**args, dark_current_map_e_s=np.full((128, 128), 2000.))
    assert hot.image_e.mean() > normal.image_e.mean()+90


def test_canonical_diagnosis_preserves_localization_and_missing_coverage():
    """One physical detector relation localizes several damaged or missing cells."""
    o = observations(); o.dark_statistics[:, 12:18, 0] += 10; o.dark_statistics[:, 1] = np.nan
    e = diagnose(o, StudyConfig())
    assert e.damaged[12:18].all() and e.damaged.sum() == 6
    assert not e.coverage[1] and np.isnan(e.dark_rate[1])
    assert any('dark_response' in c for c in e.records[-1]['candidates'])


def test_association_ignores_a_brighter_distant_blob():
    """A common predicted target gate prevents the old global-brightest pathology."""
    cfg = CameraConfig(width=96)
    processor = ClassicalOpNav(cfg.calibration(), OpNavConfig(filter_gain=1.))
    pixels = np.zeros((96, 96)); pixels[40:50, 40:50] = 100; pixels[5:15, 5:15] = 1000
    frame = ImageFrame(1., .005, pixels, (0, 0, 96, 96))
    m = processor.process(frame, quaternion([0., 0.]), np.zeros(3), [-1., 0., 0.],
                          predicted_pixels=[45., 45.], association_radius_pixels=20.)
    assert m.valid and np.linalg.norm(np.asarray(m.centroid_pixels)-[44.5, 44.5]) < 3
    assert processor.last_region[44, 44] and not processor.last_region[9, 9]


def test_flyby_scaling_and_reference_derivative():
    """Timing follows b/v and rates agree with finite differences for both axes."""
    c = StudyConfig(); scene = make_scene(1, 'development', 123, c, 1000., 'fixture')
    assert scene['true_ephemeris'][0] == pytest.approx(scene['distance']/10000.)
    assert scene['cadence']*16 == pytest.approx(scene['true_ephemeris'][0])
    ep = np.array([200., 100., .4, .001, -.002]); t = 50.; delta = 1e-3
    a, rate = reference(t, ep)
    np.testing.assert_allclose(rate, (reference(t+delta, ep)[0]-reference(t-delta, ep)[0])/(2*delta), rtol=1e-7)
    np.testing.assert_allclose(angles(np.array([np.cos(a[0])*np.cos(a[1]), np.sin(a[0])*np.cos(a[1]), np.sin(a[1])])), a)


def test_pointing_rate_settling_and_previous_feedback():
    """Navigation moves the next pointing command within finite physical limits."""
    cfg = CameraConfig(width=96)
    p = TrackingPointing([200., 100., 0., 0., 0.], cfg, [47.5, 47.5], .01, [0., 0.])
    p.initialize(); initial = p.state.copy()
    p.i.placement.write(np.array([20., 47.5]), 0.)
    p.i.estimate.write(TrackingState(0., np.array([.002, 0., 0., 0.]), np.eye(4)), 0.)
    p.update(.1)
    assert np.linalg.norm(p.state-initial) <= .001+1e-10
    assert not p.o.ready.read().value
    # The inference feature includes measured tracking lag; it cannot simply
    # expose the simulator's constant attitude-sensor bias.
    assert np.linalg.norm(p.measured_command_error()-p.bias) > .001
    p.update(4.)
    assert p.o.ready.read().value
    target = reference(4., p.ephemeris)[0]+[.002, 0.]-p.pixel_angle([20., 47.5])
    np.testing.assert_allclose(p.state, target)
    np.testing.assert_allclose(p.measured_command_error(), p.bias, atol=1e-12)


def test_stale_measurements_do_not_update_navigation():
    """An old exposure cannot satisfy readiness or be assimilated repeatedly."""
    from asteroid_flyby_syssim.nodes.imaging.opnav import OpticalEstimate
    nav = TrackingFilter([200., 100., 0., 0., 0.], 10.); nav.initialize()
    m = OpticalEstimate(.1, True, (1., 0., 0.), (1e-8, 1e-8), (47., 47.), 10., 100., 10., 0., 1., 0., epoch_s=.0975)
    nav.i.measurement.write(m, .1); nav.i.ready.write(True, .1); nav.update(.5)
    assert not nav.accepted and not nav.events[-1]['fresh']
    count = len(nav.events); nav.update(.6); assert len(nav.events) == count


def test_reacquisition_semantics_and_all_symbolic_histories():
    """Actual Scallop derivations agree with all 256 procedural histories."""
    state = (0, 0, 0, 0)
    for bit in (False, False):
        state = advance_tracker(state, bit)
    assert state[0] == 1
    state = advance_tracker(advance_tracker(state, True), True)
    assert state[0] == 0
    for bit in (False, False, False, False, False, False, False):
        state = advance_tracker(state, bit)
    assert state[0] == 2
    states, complete, proofs = symbolic_histories()
    assert len(proofs) and complete.any() and not complete.all()
    for h, bits in enumerate(WORLDS):
        row, good = history_states(bits)
        np.testing.assert_array_equal(states[h], row); assert complete[h] == good


def test_actual_scallop_gradient_matches_numerical_difference():
    """A semantic correction changes differentiable history completion support."""
    policy = HistoryPolicy()
    logits = torch.zeros((1, 256), requires_grad=True)
    weights = logits.softmax(-1); value = policy(weights).sum(); value.backward()
    assert logits.grad.abs().max() > 0
    h = int(np.flatnonzero(symbolic_histories()[1])[0]); eps = 1e-3
    a, b = logits.detach().clone(), logits.detach().clone(); a[0, h] += eps; b[0, h] -= eps
    numerical = (policy(a.softmax(-1))-policy(b.softmax(-1)))/(2*eps)
    assert float(logits.grad[0, h]) == pytest.approx(float(numerical), abs=2e-5)


class ConstantField:
    """Controlled signed measurement bias for testing feedback and history weights."""

    def __init__(self, bias=0.):
        """Keep a systematic bias identical across exposures."""
        self.bias = bias

    def query(self, points, radius, slot):
        """Provide well-conditioned noise and independent detector dropout."""
        n = len(points)
        return dict(bias=torch.tensor([self.bias, 0.]).expand(n, 2),
                    covariance=torch.eye(2).expand(n, 2, 2)*1e-8,
                    dropout=torch.full((n,), .1), coverage=torch.ones(n))


def test_forecast_mass_feedback_and_persistent_bias():
    """Conditional histories normalize and repeated bias accumulates coherently."""
    torch.set_num_threads(1); o, c = observations(), StudyConfig()
    normal = forecast(o, ConstantField(), [47.5, 47.5], c)
    biased = forecast(o, ConstantField(.0015), [47.5, 47.5], c)
    torch.testing.assert_close(biased['weights'].sum(-1), torch.ones(1))
    assert float(biased['error'][0]) > float(normal['error'][0])+.5
    probabilities = biased['conditional'][0].numpy()
    for k in range(8):
        for prefix in np.unique(WORLDS[:, :k], axis=0):
            matching = (WORLDS[:, :k] == prefix).all(1)
            assert np.ptp(probabilities[matching, k]) < 1e-6


@pytest.mark.parametrize('optimum', ([26.3, 61.7], [0., 95.], [47.5, 47.5]))
def test_optimizer_continuity_budget_and_determinism(optimum):
    """Interior/boundary solutions refine below pixel resolution under one budget."""
    c, o = StudyConfig(), observations(); calls = []
    def evaluate(point):
        """Use an analytic bowl with a known continuous optimum."""
        calls.append(tuple(point)); return Prediction(float(np.sum((point-optimum)**2)), .001)
    point, p, audit = optimize_placement(o, evaluate, c)
    assert len(calls) == len(set(calls)) <= 256
    assert np.linalg.norm(point-optimum) < .6
    again, _, _ = optimize_placement(o, evaluate, c)
    np.testing.assert_array_equal(point, again)
    assert audit['evaluations'] <= c.optimizer_budget


def test_optimizer_narrow_region_and_all_infeasible():
    """Risk and feasibility dominate attractive costs and expose fallback honestly."""
    c, o = StudyConfig(), observations()
    def evaluate(point):
        """A lower-cost dangerous region must lose to a safe narrow strip."""
        return Prediction(float(np.sum((point-[20., 20.])**2)), .01 if 45 < point[0] < 50 else .8)
    point, p, audit = optimize_placement(o, evaluate, c)
    assert 45 < point[0] < 50 and not audit['risk_limit_unmet']
    point, p, audit = optimize_placement(o, lambda x: Prediction(0., .9, feasible=False, violation=float(np.linalg.norm(x-30))), c)
    assert audit['fallback'] and audit['risk_limit_unmet']


def test_neural_evidence_has_positive_covariance_and_rule_gradients():
    """Continuous quality heads keep gradients through the real Scallop join."""
    torch.set_num_threads(1); o, c = observations(), StudyConfig(); e = diagnose(o, c)
    features = measured_features(o, e); model = CapabilityEvidence(len(features), c.grid)
    field = NeuralField(model, o, e, c, np.zeros_like(features), np.ones_like(features))
    values = field.query(torch.tensor([[47.5, 47.5]]), 12., 0)
    assert torch.linalg.eigvalsh(values['covariance']).min() > 0
    result = forecast(o, field, [[47.5, 47.5], [30., 30.]], c, HistoryPolicy())
    (result['objective'].sum()+result['risk'].sum()).backward()
    assert model.measurement[-1].weight.grad.abs().max() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


def test_group_split_and_version_boundary(tmp_path):
    """Partners stay together, and old discrete-action artifacts fail explicitly."""
    o = observations(); scenes = [dict(group=f'g{i//2}') for i in range(6)]
    d = Dataset([o]*6, np.zeros((6, 2, 2)), np.zeros((6, 2, 4)), np.zeros((6, 2, 8, 2)),
                np.zeros((6, 2, 8), bool), np.ones((6, 36)), dict(format=FORMAT, groups=3, scenes=scenes))
    assert len(d.groups(2).observations) == 4
    path = tmp_path/'dataset.npz'; d.save(path); restored = Dataset.load(path)
    np.testing.assert_array_equal(restored.observations[0].images, o.images)
    import json
    meta = json.loads(path.with_suffix('.json').read_text()); meta['format'] = 'opnav-capability-v2'
    path.with_suffix('.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='Incompatible'):
        Dataset.load(path)


class UnavailableLabels:
    """Make accidental access to an unpurchased semantic annotation fail loudly."""

    def __getitem__(self, index):
        """Reject semantic-label reads while outcome supervision stays available."""
        raise AssertionError('Zero-annotation training accessed a semantic label')


def test_zero_annotation_training_keeps_semantic_labels_inaccessible():
    """Every model trains and selects a checkpoint without hidden predicate labels."""
    o = observations(); points = np.tile([[47.5, 47.5], [30., 45.]], (2, 1, 1))
    outcomes = np.tile([[.1, 0., 0., 0.], [.4, 0., .2, 0.]], (2, 1, 1))
    data = Dataset([o, o], points, outcomes, UnavailableLabels(), np.ones((2, 2, 8), bool),
                   UnavailableLabels(), dict(groups=1, scenes=[dict(group='g0')]*2))
    models = fit_models(data, data, replace(StudyConfig(), updates=1), seed=5, annotations=0)
    assert {m.method for m in models} == {'direct', 'supervised', 'nsp'}
    assert all(m.annotations == 0 and m.episodes == 1 for m in models)


def test_executive_all_infeasible_fallback_and_single_decision():
    """An infeasible placement enters bounded search and cannot silently be replanned."""
    from asteroid_flyby_syssim.study.opnav.recovery import RecoveryExecutive
    c = StudyConfig(); executive = RecoveryExecutive([47.5, 47.5], c.decision_s+np.arange(1, 9), c)
    executive.initialize(); executive.select([5., 5.], fallback=True)
    executive.update(c.decision_s+.1)
    assert executive.o.searching.read().value
    np.testing.assert_allclose(executive.o.placement.read().value, [47.5, 47.5])
    with pytest.raises(RuntimeError, match='only once'):
        executive.select([20., 20.])


def test_zero_failure_bound_counts_independent_groups():
    """Duplicate variants cannot turn two successful groups into strong reliability evidence."""
    from asteroid_flyby_syssim.study.opnav.experiment import summarize
    scenes = [dict(group=f'g{i//2}') for i in range(4)]
    records = [dict(methods=dict(retain=dict(actual=dict(error=.1, lost=False)))) for _ in scenes]
    row = summarize(records, scenes)['retain']
    assert row['loss'] == 0 and row['loss_upper95'] == pytest.approx(1-.05**.5)
    repeated = summarize(records*2, scenes*2)['retain']
    assert repeated['loss_upper95'] == row['loss_upper95']
    assert repeated['error_interval']['groups'] == 2
