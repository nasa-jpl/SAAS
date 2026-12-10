"""Rendered replay, evidence calibration, and interventions for the tracking study.

Truth is used here exclusively to audit explanations and completed outcomes.
Interventions follow Koh et al. (2020), https://proceedings.mlr.press/v119/koh20a.html:
a meaningful named prediction must support an inspectable correction, even when
that correction does not improve the decision. A failure is never hidden.
"""
import json
import numpy as np
import torch
from .simulation import camera_config, run_scene
from ...nodes.imaging.camera import MitsubaCamera
from .diagnosis import diagnose
from .optimizer import optimize_placement
from .recovery import ForecastEvaluator
from .logic import history_states


def save_rollout(path, observation, rollout):
    """Keep initial measurements and all eight actual images alongside the trace."""
    np.savez_compressed(path, initial=observation.images, images=rollout.images,
        times=rollout.times, errors=rollout.errors, centers=rollout.centers,
        accepted=rollout.accepted, genuine=rollout.genuine,
        measurement_errors=rollout.measurement_errors, coverage=observation.coverage)


def validate_replays(data, config, output):
    """Re-render healthy, damaged, failed and reacquired counterfactual trajectories."""
    selections = [('healthy', 0, 0)]
    damaged = np.arange(1, len(data.observations), 2)
    selections.append(('damaged', int(damaged[np.argmax(data.outcomes[damaged, 0, 0])]), 0))
    for category, condition in (
        ('encounter_loss', data.outcomes[:, :, 1].astype(bool)),
        ('reacquisition', np.array([[np.any(history_states(bits)[0][:, 0] == 1) and not lost
                                    for bits, lost in zip(row, outcome[:, 1])]
                                   for row, outcome in zip(data.accepted, data.outcomes)]))):
        candidates = np.argwhere(condition)
        if len(candidates):
            # Prefer a placement admitted by the common footprint constraint.
            fits = [j for j, (i, a) in enumerate(candidates)
                    if (data.placements[i, a] >= max(data.observations[i].radii_forecast)+1).all()
                    and (data.placements[i, a]+max(data.observations[i].radii_forecast)+1 <= config.width-1).all()]
            i, a = candidates[fits[0] if fits else 0]
            selections.append((category, int(i), int(a)))
    results, renderers = [], {}
    for category, i, a in selections:
        scene = data.metadata['scenes'][i]
        if scene['body'] not in renderers:
            renderers[scene['body']] = MitsubaCamera(scene['body'], camera_config(config))
        o, live = run_scene(scene, renderers[scene['body']], config, data.placements[i, a])
        expected = data.outcomes[i, a]
        # CUDA floating-point/Monte Carlo differences need not be bit identical.
        # Acceptance and encounter state must agree; squared-error tolerance is
        # 0.005 (1 mrad)^2 plus 3%, and is published with the measured difference.
        same_decisions = np.array_equal(live.accepted, data.accepted[i, a]) and live.lost == bool(expected[1])
        same_error = np.isclose(live.error, expected[0], atol=.005, rtol=.03)
        file = f'replay-{category}.npz'; save_rollout(output/file, o, live)
        radius = max(o.radii_forecast)+1
        point = data.placements[i, a]
        results.append(dict(category=category, scene=scene['id'], point=point.tolist(),
            admitted=bool(((point >= radius) & (point+radius <= config.width-1)).all()),
            expected_error=float(expected[0]), error_delta=float(live.error-expected[0]),
            decisions_match=bool(same_decisions), passed=bool(same_decisions and same_error),
            actual=live.summary(), events=live.events, file=file))
    (output/'live-replay.json').write_text(json.dumps(results, indent=2))
    if not all(row['passed'] for row in results):
        raise AssertionError('Physical replay disagrees with the saved counterfactual; see live-replay.json')
    return results


class BiasIntervention:
    """Replace one spatial signed-bias component using offline observed evidence."""

    def __init__(self, base, cell, axis, correction, config):
        """Keep every other neural output and the shared planner unchanged."""
        self.base, self.cell, self.axis = base, np.asarray(cell), axis
        self.correction, self.config = correction, config

    def query(self, points, radius, slot):
        """Apply a cell-local correction at every forecast time; leave noise intact."""
        values = self.base.query(points, radius, slot)
        cells = torch.floor(points/(self.config.width/self.config.grid)).long()
        inside = (cells == torch.as_tensor(self.cell)).all(-1)
        bias = values['bias'].clone()
        bias[:, self.axis] = torch.where(inside, self.correction, bias[:, self.axis])
        return {**values, 'bias': bias}


def semantic_audit(data, records, models, config, directory):
    """Compare requested-position quality predictions with held-out rendered outcomes."""
    output = {}
    for model in models:
        if model.method == 'direct':
            continue
        residuals, mahalanobis, dropout, missing, risks, losses = [], [], [], [], [], []
        for i, (o, row) in enumerate(zip(data.observations, records)):
            field = model.field(o, diagnose(o, config, registration=True), config)
            method = row['methods'][model.method]
            with np.load(directory/f'{i:05d}-{model.method}.npz') as saved:
                y = saved['measurement_errors']; accepted = saved['accepted']
            with torch.no_grad():
                for k in range(8):
                    values = field.query(torch.tensor([method['point']]), float(o.radii_forecast[k]), k)
                    dropout.append(float(values['dropout'][0])); missing.append(float(not accepted[k]))
                    if np.isfinite(y[k]).all():
                        delta = y[k]-values['bias'][0].numpy()
                        residuals.append(np.linalg.norm(delta))
                        mahalanobis.append(float(delta@np.linalg.solve(values['covariance'][0].numpy(), delta)))
            risks.append(method['predicted']['risk']); losses.append(float(method['actual']['lost']))
        output[model.method] = dict(bias_rmse_mrad=float(np.sqrt(np.mean(np.square(residuals)))*1000) if residuals else None,
            ellipse_90_coverage=float(np.mean(np.asarray(mahalanobis) <= 4.605)) if mahalanobis else None,
            dropout_brier=float(np.mean((np.asarray(dropout)-missing)**2)), dropout=dropout, missing=missing,
            risks=risks, losses=losses,
            caveat='Quality is queried at requested placement; actual feedback can move the footprint.')
    return output


def make_cases(data, records, models, config, output):
    """Show an actual NSP failure and better physical alternative, without changing training."""
    nsp = next(m for m in models if m.method == 'nsp')
    # Prefer an avoidable lost encounter, then an accuracy violation, then the
    # largest positive accuracy regret. Do not relabel the latter as lost lock.
    def failure_key(i):
        """Rank documented failures by physical severity, not explanation quality."""
        a, b = records[i]['methods']['nsp']['actual'], records[i]['methods']['best_tested']['actual']
        return (bool(a['lost'] and not b['lost']), bool(a['error'] > 1 and b['error'] <= 1), a['error']-b['error'])
    i = max(range(len(records)), key=failure_key)
    scene, o, row = data.metadata['scenes'][i], data.observations[i], records[i]
    selected, better = row['methods']['nsp'], row['methods']['best_tested']
    renderer = MitsubaCamera(scene['body'], camera_config(config))
    before_o, before = run_scene(scene, renderer, config, selected['point'], fallback=selected['search']['fallback'])
    _, after = run_scene(scene, renderer, config, better['point'])
    save_rollout(output/'nsp-failure.npz', before_o, before)
    save_rollout(output/'nsp-alternative.npz', before_o, after)
    category = ('lost_encounter' if before.lost and not after.lost else
                'accuracy_requirement' if before.error > 1 and after.error <= 1 else
                'accuracy_regret' if before.error > after.error else 'no_avoidable_failure_found')
    field = nsp.field(o, diagnose(o, config, registration=True), config)
    intervention = dict(status='no_valid_bias_label')
    valid = np.flatnonzero(np.isfinite(before.measurement_errors).all(-1))
    if len(valid):
        k = int(valid[0]); point = np.asarray(selected['point'])
        with torch.no_grad():
            predicted = field.query(torch.as_tensor(point[None], dtype=torch.float32), float(o.radii_forecast[k]), k)['bias'][0].numpy()
        label = before.measurement_errors[k]
        axis = int(np.argmax(np.abs(predicted-label)))
        cell = np.clip(np.floor(point/(config.width/config.grid)).astype(int), 0, config.grid-1)
        corrected = BiasIntervention(field, cell, axis, float(label[axis]), config)
        evaluator = ForecastEvaluator(o, corrected, config)
        from dataclasses import replace
        point, prediction, audit = optimize_placement(o, evaluator, replace(config, risk_limit=nsp.risk_limit))
        _, live = run_scene(scene, renderer, config, point, fallback=audit['fallback'])
        save_rollout(output/'nsp-intervention.npz', before_o, live)
        intervention = dict(status='evaluated', cell=cell.tolist(), component=['azimuth', 'elevation'][axis],
            before_rad=float(predicted[axis]), corrected_rad=float(label[axis]), label_slot=k,
            interpretation='Offline local bias correction, assumed persistent across slots; no new inference sensor.',
            point=point.tolist(), prediction=dict(error=prediction.error, risk=prediction.risk), actual=live.summary(),
            changed=bool(np.linalg.norm(point-selected['point']) > .25), witnesses=evaluator.explain(point), file='nsp-intervention.npz')
    result = dict(index=i, scene=scene['id'], category=category, selected=selected, alternative=better,
                  selected_replay=before.summary(), alternative_replay=after.summary(), intervention=intervention,
                  semantics=semantic_audit(data, records, models, config, output/'development-evaluation'))
    (output/'cases.json').write_text(json.dumps(result, indent=2))
    return result
