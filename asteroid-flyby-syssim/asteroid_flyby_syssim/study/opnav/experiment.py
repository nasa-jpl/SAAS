"""Gated continuous-tracking study with matched physical evaluation.

A failed pilot is a result, not permission to change frozen factors until NSP
wins. Keep independent scene groups, label counts, counterfactual render counts
and inference query budgets distinct in every exported comparison.
"""
import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from scipy.stats import beta
from rich.console import Console
from rich.table import Table
from .simulation import StudyConfig, Dataset, generate, camera_config, run_scene, FORMAT
from ...nodes.imaging.camera import MitsubaCamera
from .diagnosis import diagnose, SpatialEvidence
from .optimizer import optimize_placement, Prediction, ranking
from .recovery import ForecastEvaluator
from .learning import fit_models, DirectEvaluator

CONSOLE = Console()
DEFAULT_OUTPUT = Path('/mnt/data1/saas-workdir/reports/opnav-continuous-tracking')


def source_hashes():
    """Record implementation hashes alongside caches and experiment results."""
    root = Path(__file__).resolve().parents[2]
    paths = list(Path(__file__).parent.glob('*.py'))+list((root/'nodes'/'imaging').glob('*.py'))
    paths += [root/'faults'/'detector.py']
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(paths)}


def load_data(output, name, body, split, count, seed, config, power):
    """Resume complete scene pairs and reject incompatible physical configurations."""
    path = output/(name+'.npz')
    if path.exists():
        data = Dataset.load(path)
        if data.metadata['groups'] == count:
            ignored = {'updates', 'learning_rate', 'seeds', 'pilot', 'development', 'train', 'validation', 'test'}
            expected = json.loads(json.dumps(asdict(config)))
            if (data.metadata['seed'] != seed or data.metadata['body'] != body or data.metadata['split'] != split
                or data.placements.shape[1] != 2**power+2
                or any(data.metadata['study'][k] != v for k, v in expected.items() if k not in ignored)):
                raise ValueError('Cached data does not match this experiment')
            return data
    start = perf_counter()
    def progress(i, n):
        """Report group-level progress while preserving paired independence."""
        CONSOLE.print(f'{name}: {i}/{n} groups, {perf_counter()-start:.1f} s')
    data = generate(body, split, count, seed, config, power, progress, path)
    data.metadata['source_hashes'] = source_hashes(); data.save(path)
    return data


def group_interval(values, scenes, seed=8801):
    """Bootstrap independent groups, never treating paired variants as independent."""
    ids = list(dict.fromkeys(s['group'] for s in scenes))
    values = np.asarray(values)
    grouped = np.array([values[[i for i, s in enumerate(scenes) if s['group'] == g]].mean(0) for g in ids])
    rng = np.random.default_rng(seed)
    samples = grouped[rng.integers(len(ids), size=(2000, len(ids)))].mean(1)
    return dict(mean=np.mean(grouped, axis=0).tolist(), lower=np.quantile(samples, .025, axis=0).tolist(),
                upper=np.quantile(samples, .975, axis=0).tolist(), groups=len(ids))


def physical_feasible(o, point, config):
    """Give the offline reference the same estimated footprint containment constraint."""
    radius = max(o.radii_forecast)+1
    return bool(((np.asarray(point) >= radius) & (np.asarray(point)+radius <= config.width-1)).all())


def summarize(records, scenes):
    """Summarize all episodes, retaining errors after tracking failure."""
    names = list(records[0]['methods'])
    result = {}
    for name in names:
        rows = [r['methods'][name] for r in records]
        errors = np.array([r['actual']['error'] for r in rows])
        losses = np.array([r['actual']['lost'] for r in rows], float)
        risk = np.array([r.get('predicted', {}).get('risk', np.nan) for r in rows])
        valid = np.isfinite(risk)
        groups = list(dict.fromkeys(s['group'] for s in scenes))
        any_loss = sum(any(losses[i] for i, s in enumerate(scenes) if s['group'] == g) for g in groups)
        # Independent groups, not paired variants, determine rare-event support.
        # A binomial upper bound on any loss in a pair conservatively bounds its
        # mean loss fraction and remains nonzero when no failures were observed.
        upper = 1. if any_loss == len(groups) else float(beta.ppf(.95, any_loss+1, len(groups)-any_loss))
        observations = [r['actual'].get('genuine_observations') for r in rows]
        result[name] = dict(error=float(errors.mean()), loss=float(losses.mean()),
            error_interval=group_interval(errors, scenes), loss_interval=group_interval(losses, scenes),
            loss_upper95=upper,
            risk_brier=float(np.mean((risk[valid]-losses[valid])**2)) if valid.any() else None,
            p95_error=float(np.quantile(errors, .95)),
            mean_inference_s=float(np.mean([r.get('seconds', 0.) for r in rows])),
            mean_observations=float(np.mean(observations)) if all(x is not None for x in observations) else None)
    return result


def evaluate(data, config, directory, models=(), progress=None):
    """Optimize from observations, then independently render each chosen placement."""
    directory.mkdir(parents=True, exist_ok=True)
    renderers, records = {}, []
    hashes = source_hashes()
    runtime = {k: v for k, v in hashes.items() if Path(k).name not in
               ('report.py', 'replay.py', 'experiment.py', 'render_validation.py', '__main__.py', '__init__.py')}
    weights = {m.method: hashlib.sha256(b''.join(t.detach().numpy().tobytes() for t in m.model.state_dict().values())
               +m.mean.tobytes()+m.scale.tobytes()+str(m.risk_limit).encode()).hexdigest() for m in models}
    for i, (o, scene) in enumerate(zip(data.observations, data.metadata['scenes'])):
        path = directory/f'{i:05d}.json'
        # This fingerprint belongs to offline evaluation, never to the evidence
        # model. Changing measured inputs, settings or reference banks invalidates
        # saved policy results even when the scene identifier remains unchanged.
        case_hash = hashlib.sha256(json.dumps((scene, asdict(config)), sort_keys=True).encode()
            +b''.join(np.asarray(value).tobytes() for value in vars(o).values())
            +data.placements[i].tobytes()+data.outcomes[i].tobytes()).hexdigest()
        if path.exists():
            saved = json.loads(path.read_text())
            if (saved.get('runtime_hashes') == runtime and saved.get('model_hashes') == weights
                and saved.get('case_hash') == case_hash):
                records.append(saved)
                continue
        if scene['body'] not in renderers:
            renderers[scene['body']] = MitsubaCamera(scene['body'], camera_config(config))
        renderer = renderers[scene['body']]
        base, registered = diagnose(o, config), diagnose(o, config, registration=True)
        fields = dict(blind=SpatialEvidence(o, config, blind=True), mbd=SpatialEvidence(o, config, base),
                      registered=SpatialEvidence(o, config, registered))
        healthy = data.observations[i-i%2]
        informed_o = replace(o, brightness=healthy.brightness, snr=healthy.snr)
        fields['informed_field'] = SpatialEvidence(informed_o, config, base, response=data.response[i])
        record = dict(scene=scene['id'], case_hash=case_hash, source_hashes=hashes, runtime_hashes=runtime, model_hashes=weights,
                      model_names=[m.method for m in models],
                      diagnosis=base.records, methods={})
        actual_cache = {}

        def actual(point, fallback=False):
            """Reuse only an identical coordinate in this same physical episode."""
            key = (*np.round(point, 10), fallback)
            if key not in actual_cache:
                _, rollout = run_scene(scene, renderer, config, point, fallback=fallback)
                actual_cache[key] = rollout
            return actual_cache[key]

        def add(name, point, predicted=None, audit=None, seconds=0., evaluator=None):
            """Keep actual outcomes separate from predictions and optimizer evidence."""
            rollout = actual(point, fallback=bool(audit and audit['fallback']))
            row = dict(point=np.asarray(point).tolist(), actual=rollout.summary(), seconds=seconds)
            if predicted is not None:
                row['predicted'] = {k: getattr(predicted, k) for k in ('error', 'risk', 'travel', 'unavailable', 'feasible', 'violation')}
            if audit is not None:
                row['search'] = audit
            if evaluator is not None:
                row['witnesses'] = evaluator.explain(point)
            record['methods'][name] = row
            np.savez_compressed(directory/f'{i:05d}-{name}.npz', times=rollout.times, errors=rollout.errors,
                centers=rollout.centers, images=rollout.images, accepted=rollout.accepted, genuine=rollout.genuine,
                measurement_errors=rollout.measurement_errors)
            row['events'] = rollout.events

        add('retain', o.placement, audit=dict(fallback=not physical_feasible(o, o.placement, config)))
        for name, field in fields.items():
            start = perf_counter(); evaluator = ForecastEvaluator(o, field, config)
            point, predicted, audit = optimize_placement(o, evaluator, config)
            add(name, point, predicted, audit, perf_counter()-start, evaluator)
        source = 'mbd' if base.trouble or base.pointing_bad or base.damaged.any() else 'blind'
        record['methods']['mbd_else_blind'] = {**record['methods'][source], 'selected_from': source}
        for model in models:
            start = perf_counter(); field = model.field(o, registered, config)
            evaluator = DirectEvaluator(field, config) if model.method == 'direct' else ForecastEvaluator(o, field, config)
            point, predicted, audit = optimize_placement(o, evaluator, replace(config, risk_limit=model.risk_limit))
            add(model.method, point, predicted, audit, perf_counter()-start,
                evaluator if model.method != 'direct' else None)
        # This reference sees outcomes and is NOT an inference method. It may
        # select any commonly feasible tested bank or deployed policy position.
        candidates = []
        for j, point in enumerate(data.placements[i]):
            if physical_feasible(o, point, config):
                error, lost, travel, down = data.outcomes[i, j]
                candidates.append((bool(lost), float(error+.05*travel+.1*down), point,
                                   dict(error=float(error), lost=bool(lost), travel=float(travel), unavailable=float(down),
                                        cost=float(error+10*lost+.05*travel+.1*down))))
        for row in record['methods'].values():
            if physical_feasible(o, row['point'], config):
                a = row['actual']
                candidates.append((a['lost'], a['cost']-10*a['lost'], np.asarray(row['point']), a))
        if candidates:
            best = min(candidates, key=lambda x: (x[0], x[1]))
            record['methods']['best_tested'] = dict(point=np.asarray(best[2]).tolist(), actual=best[3])
        else:
            record['methods']['best_tested'] = {**record['methods']['retain'], 'no_feasible_placement': True}
        path.write_text(json.dumps(record, indent=2))
        records.append(record)
        if progress:
            progress(i+1, len(data.observations))
    return records, summarize(records, data.metadata['scenes'])


def pilot_gates(records, methods, scenes, config):
    """Apply the frozen accuracy-at-matched-reliability gate without tuning it."""
    controls = ('retain', 'blind', 'mbd', 'registered', 'mbd_else_blind')
    qualifying = [name for name in controls if methods[name]['loss'] <= config.risk_limit]
    baseline = min(qualifying, key=lambda name: methods[name]['error']) if qualifying else min(controls, key=lambda n: (methods[n]['loss'], methods[n]['error']))
    b, informed, reference = methods[baseline], methods['informed_field'], methods['best_tested']
    gain = 1-informed['error']/max(b['error'], 1e-12)
    gap = informed['error']/max(reference['error'], 1e-12)-1
    paired = np.array([[r['methods']['informed_field']['actual']['error']-r['methods'][baseline]['actual']['error'],
                       float(r['methods']['informed_field']['actual']['lost'])-float(r['methods'][baseline]['actual']['lost'])] for r in records])
    gates = dict(reference_retention=reference['loss'] <= .05,
                 conventional_reliability=bool(qualifying),
                 informed_reliability=informed['loss'] <= .05 and informed['loss'] <= b['loss']+.02,
                 accuracy_headroom=gain >= .20,
                 predictor_adequacy=gap <= .10 and informed['loss'] <= reference['loss']+.02)
    return dict(passed=all(gates.values()), gates=gates, baseline=baseline, accuracy_gain=gain,
                predictor_error_gap=gap, paired_error_loss_interval=group_interval(paired, scenes))


def train_progress(method, seed, row):
    """Report validation outcomes rather than only an optimization loss."""
    CONSOLE.print(f'{method}/{seed}, update {row["update"]}: {row["selection"]}')


def development_models(data, config, output):
    """Exercise training and interventions without making sample-efficiency claims."""
    count = data.metadata['groups']
    training = data.groups(max(4, count//2))
    indices = np.arange(len(training.observations), len(data.observations))
    split = max(2, len(indices)//2//2*2)
    validation, testing = data.take(indices[:split]), data.take(indices[split:])
    if not testing.observations:
        testing = validation
    models = fit_models(training, validation, replace(config, updates=40), 11, min(4, training.metadata['groups']), train_progress)
    for m in models:
        m.save(output/f'development-{m.method}.pt')
    records, metrics = evaluate(testing, config, output/'development-evaluation', models,
                               lambda i, n: CONSOLE.print(f'Development evaluation {i}/{n}'))
    testing.save(output/'development-test.npz')
    return models, testing, records, metrics


def campaign(output, config):
    """Run nested sample/annotation sweeps only after a successful frozen pilot."""
    training = load_data(output, 'training', 'Ceres', 'train', config.train, 62001, config, 4)
    validation = load_data(output, 'validation', 'Ceres', 'validation', config.validation, 62002, config, 4)
    panels = {name: load_data(output, name, body, split, config.test, seed, config, 4) for name, body, split, seed in
              [('iid', 'Ceres', 'test', 62003), ('compositional', 'Ceres', 'compositional', 62004), ('transfer', 'Eros', 'test', 62005)]}
    rows = []
    settings = [(n, min(n, 16)) for n in (32, 64, 128, 256, 512)]+[(512, n) for n in (0, 8, 32, 128, 512)]
    for episodes, annotations in settings:
        for seed in config.seeds:
            models = fit_models(training.groups(episodes), validation, config, seed, annotations, train_progress)
            tag = f'n{episodes}-labels{annotations}-seed{seed}'
            for m in models:
                m.save(output/f'{tag}-{m.method}.pt')
            for panel, data in panels.items():
                _, metrics = evaluate(data, config, output/'campaign'/tag/panel, models)
                rows.append(dict(episodes=episodes, annotations=annotations, seed=seed, panel=panel, methods=metrics))
            (output/'learning-curves.json').write_text(json.dumps(rows, indent=2))
    return rows


def main():
    """Generate, validate, gate and report the continuous-recovery experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--stage', choices=('development', 'pilot', 'all'), default='all')
    parser.add_argument('--variant', default='cuda_ad_rgb')
    args = parser.parse_args()
    output = args.output; output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1); config = StudyConfig(variant=args.variant)
    start = perf_counter()
    manifest = dict(format=FORMAT, study=asdict(config), source_hashes=source_hashes(), stage=args.stage)
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    development = load_data(output, 'development', 'pilot', 'development', config.development, 61091, config, 4)
    models, testing, demo_records, demo_metrics = development_models(development, config, output)
    result = dict(manifest=manifest, development=dict(methods=demo_metrics, status='40_update_implementation_check'),
                  campaign='not_requested')
    if args.stage != 'development':
        # The confirmatory seed and distributions are fixed before any pilot outcome.
        frozen = output/'frozen-protocol.json'
        if frozen.exists():
            old = json.loads(frozen.read_text())
            if old['study'] != json.loads(json.dumps(asdict(config))) or old['seed'] != 61093:
                raise ValueError('Existing frozen protocol differs; use a separate experiment directory')
        else:
            frozen.write_text(json.dumps(dict(study=asdict(config), seed=61093,
                source_hashes=source_hashes(), gates=dict(reference_retention=.95, loss_limit=.05, loss_noninferiority=.02,
                    accuracy_reduction=.20, predictor_error_gap=.10)), indent=2))
        pilot = load_data(output, 'pilot', 'pilot', 'pilot', config.pilot, 61093, config, 5)
        records, metrics = evaluate(pilot, config, output/'pilot-evaluation', progress=lambda i,n: CONSOLE.print(f'Pilot evaluation {i}/{n}'))
        gates = pilot_gates(records, metrics, pilot.metadata['scenes'], config)
        result['pilot'] = dict(methods=metrics, **gates)
        result['campaign'] = 'not_run_failed_physics_gate' if not gates['passed'] else 'ready'
        if gates['passed'] and args.stage == 'all':
            result['learning_curves'] = campaign(output, config); result['campaign'] = 'completed'
    from .replay import validate_replays, make_cases
    result['replays'] = validate_replays(development, config, output)
    result['cases'] = make_cases(testing, demo_records, models, config, output)
    result['seconds'] = perf_counter()-start
    (output/'results.json').write_text(json.dumps(result, indent=2))
    from .report import write_report
    write_report(output, result)
    table = Table('Policy', 'Mean squared error / (1 mrad)²', 'Encounter retention')
    for name, values in result.get('pilot', result['development'])['methods'].items():
        table.add_row(name, f'{values["error"]:.4f}', f'{1-values["loss"]:.1%}')
    CONSOLE.print(table)


if __name__ == '__main__':
    main()
    CONSOLE.print(f'Report: {output/"REPORT.html"}; campaign: {result["campaign"]}')


if __name__ == '__main__':
    main()
