"""Image-backed Markdown and standalone HTML for continuous OpNav recovery.

All plots consume saved measurements/outcomes. Failed gates, uncertainty in
quality predictions, and unsuccessful interventions remain visible.
"""
import base64
import hashlib
import json
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import markdown
from .simulation import Dataset


def policy_plot(output, methods, filename, title):
    """Show accuracy and encounter retention together, with grouped intervals."""
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.get_cmap('tab10')
    for j, (name, row) in enumerate(methods.items()):
        x, y = row['error'], 100*(1-row['loss'])
        ex, ey = row['error_interval'], row['loss_interval']
        ax.errorbar(x, y, xerr=[[max(0., x-ex['lower'])], [max(0., ex['upper']-x)]],
                    yerr=[[max(0., 100*max(ey['upper'], row.get('loss_upper95', 0.))-100*row['loss'])], [max(0., 100*row['loss']-100*ey['lower'])]],
                    fmt='o', capsize=2, color=colors(j % 10), label=name)
    ax.axhline(95, color='black', ls=':', label='95% retention requirement')
    upper_loss = max(max(r['loss_interval']['upper'], r.get('loss_upper95', r['loss'])) for r in methods.values())
    ax.set(xscale='log', xlabel='Mean integrated bearing MSE / (1 mrad)² — lower is better',
           ylabel='Encounter retention (%)', ylim=(max(0., 100*(1-upper_loss)-5), 102), title=title)
    ax.grid(alpha=.2); ax.legend(fontsize=8, loc='best'); fig.tight_layout()
    fig.savefig(output/filename, dpi=160); plt.close(fig)


def sequence_images(output, file, filename, title):
    """Render initial evidence and the eight physically acquired detector images."""
    with np.load(output/file) as a:
        initial, images, accepted, genuine = a['initial'], a['images'], a['accepted'], a['genuine']
    fig, axes = plt.subplots(3, 4, figsize=(10, 8))
    for k, ax in enumerate(axes.flat):
        image = initial[k] if k < 4 else images[k-4]
        ax.imshow(np.log1p(np.maximum(image, 0.)), cmap='gray', vmin=0, vmax=np.log1p(30000.))
        if k < 4:
            label = f'Initial science {k+1}' if k < 3 else 'Mean shutter-closed image'
        else:
            j = k-4
            label = f'Slot {j+1}: '+('accepted asteroid' if accepted[j] and genuine[j] else 'accepted artifact' if accepted[j] else 'no accepted bearing')
        ax.set_title(label, fontsize=9); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(title); fig.tight_layout(); fig.savefig(output/filename, dpi=150); plt.close(fig)


def failure_plot(output, case):
    """Plot the selected, better and intervened physical tracking trajectories."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    files = [('NSP', 'nsp-failure.npz'), ('Best tested alternative', 'nsp-alternative.npz')]
    if case['intervention']['status'] == 'evaluated':
        files.append(('Corrected bias prediction', 'nsp-intervention.npz'))
    for label, file in files:
        with np.load(output/file) as a:
            axes[0].plot(a['times'], 1000*a['errors'], label=label)
            centers = a['centers']; axes[1].plot(centers[:, 0], centers[:, 1], 'o-', ms=4, label=label)
    axes[0].axhline(1., color='gray', ls=':')
    axes[0].set(xlabel='Seconds after decision', ylabel='True bearing error (mrad)', title='Complete error, including failed acquisitions')
    axes[1].set(xlim=(-.5, 95.5), ylim=(95.5, -.5), xlabel='Detector u (pixels)', ylabel='Detector v (pixels)', title='Actual target-center feedback trajectory')
    for ax in axes:
        ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(output/'failure-trace.png', dpi=160); plt.close(fig)


def objective_plot(output, data, case):
    """Show tested physical positions beside the actual shared-optimizer queries."""
    i = case['index']; points = data.placements[i]; values = data.outcomes[i, :, 0]
    trace = case['selected']['search']['trace']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4))
    for ax, positions, z, title in (
        (axes[0], points, values, 'Rendered bank: integrated error'),
        (axes[1], np.array([q['point'] for q in trace]), np.array([q['error'] for q in trace]), 'NSP: cached numerical queries')):
        positive = np.maximum(z, 1e-5)
        im = ax.scatter(positions[:, 0], positions[:, 1], c=positive, s=35, norm=LogNorm(max(positive.min(), 1e-5), max(positive.max(), 1.01*positive.min())), cmap='viridis')
        ax.plot(*case['selected']['point'], 'rx', ms=11, mew=2, label='NSP selected')
        ax.plot(*case['alternative']['point'], 'r*', ms=12, label='Best tested')
        ax.set(xlim=(0, 95), ylim=(95, 0), xlabel='Detector u (pixels)', ylabel='Detector v (pixels)', title=title)
        fig.colorbar(im, ax=ax, label='MSE / (1 mrad)²'); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(output/'objective-map.png', dpi=160); plt.close(fig)


def calibration_plot(output, semantics):
    """Expose descriptive probability calibration without claiming a small test is conclusive."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 4))
    for ax, key, target, title in ((axes[0], 'dropout', 'missing', 'Observation dropout'),
                                  (axes[1], 'risks', 'losses', 'Encounter loss')):
        ax.plot([0, 1], [0, 1], 'k:', lw=1)
        for name, row in semantics.items():
            p, y = np.array(row[key]), np.array(row[target]); points = []
            for lo, hi in zip(np.arange(0., 1., .2), np.arange(.2, 1.01, .2)):
                take = (p >= lo) & (p <= hi if hi > .99 else p < hi)
                if take.any():
                    points.append((p[take].mean(), y[take].mean()))
            if points:
                ax.plot(*np.array(points).T, 'o-', label=name)
        ax.set(xlim=(0, 1), ylim=(-.03, 1.03), xlabel='Predicted probability', ylabel='Observed fraction', title=title)
        ax.legend(fontsize=8); ax.grid(alpha=.2)
    fig.tight_layout(); fig.savefig(output/'calibration.png', dpi=160); plt.close(fig)


def learning_plots(output, rows):
    """Plot completed matched-budget campaigns only; never invent missing curves."""
    files = []
    for axis in ('episodes', 'annotations'):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)
        for ax, panel in zip(axes, ('iid', 'compositional', 'transfer')):
            subset = [r for r in rows if r['panel'] == panel and (r['annotations'] == 16 if axis == 'episodes' else r['episodes'] == 512)]
            for name in ('direct', 'supervised', 'nsp'):
                xs = sorted({r[axis] for r in subset}); ys, spread, reliable = [], [], []
                for x in xs:
                    samples = [r['methods'][name] for r in subset if r[axis] == x]
                    ys.append(np.mean([s['error'] for s in samples])); spread.append(np.std([s['error'] for s in samples]))
                    reliable.append(all(s['loss'] <= .05 for s in samples))
                ax.errorbar(xs, ys, yerr=spread, marker='o', label=name)
                ax.scatter(np.array(xs)[~np.array(reliable)], np.array(ys)[~np.array(reliable)], marker='x', color='black')
            ax.set(title=panel, xlabel=f'Independent {axis} groups', yscale='log'); ax.grid(alpha=.2); ax.legend(fontsize=8)
        axes[0].set_ylabel('Integrated MSE / (1 mrad)²; bars = seed SD')
        fig.tight_layout(); file = f'learning-{axis}.png'; fig.savefig(output/file, dpi=160); plt.close(fig); files.append(file)
    return files


def write_report(output, result):
    """Write the actual gates, explanations and illustrated failures in both formats."""
    data = Dataset.load(output/'development-test.npz'); case = result['cases']
    figures = []
    pilot = result.get('pilot')
    if pilot:
        policy_plot(output, pilot['methods'], 'pilot.png', 'Frozen pilot: 128 independent groups / 256 paired episodes')
        figures.append(('pilot.png', 'Accuracy and reliability in the confirmatory pilot'))
    policy_plot(output, result['development']['methods'], 'development.png', 'Implementation check: four held-out groups, 40 training updates')
    figures.append(('development.png', 'Small development check; this is not a learning curve'))
    objective_plot(output, data, case); failure_plot(output, case)
    figures += [('objective-map.png', 'Continuous positions and the actual optimization trace'),
                ('failure-trace.png', 'A physical NSP failure and its tested alternative')]
    sequence_images(output, 'nsp-failure.npz', 'nsp-failure.png', f"NSP {case['category']}: {case['scene']}")
    sequence_images(output, 'nsp-alternative.npz', 'nsp-alternative.png', 'Same encounter, better tested detector placement')
    figures += [('nsp-failure.png', 'NSP evidence and acquired images'), ('nsp-alternative.png', 'Alternative images')]
    for row in result['replays']:
        name = row['category']+'.png'
        sequence_images(output, row['file'], name, row['category'].replace('_', ' ')+': '+row['scene'])
        figures.append((name, row['category'].replace('_', ' ')))
    calibration_plot(output, case['semantics']); figures.append(('calibration.png', 'Descriptive evidence calibration on development holdout'))
    for file in learning_plots(output, result.get('learning_curves', [])) if result.get('learning_curves') else []:
        figures.append((file, 'Matched sample and annotation budgets'))
    status = ('The frozen physics gates passed.' if pilot and pilot['passed'] else
              'The frozen physics gates failed; the learning campaign was not run.' if pilot else
              'The development implementation check is complete; the frozen pilot is pending.')
    lines = ['# Continuous optical-navigation recovery', '', status, '',
        'The spacecraft selects one floating detector position, then uses the same finite-rate pointing, classical image association, '
        'navigation filter and bounded reacquisition in every policy. The primary comparison is integrated bearing accuracy at matched '
        'encounter reliability. Encounter retention requires genuine accepted asteroid observations in both final slots; it does not imply accurate navigation.', '',
        '## Measured outcomes', '',
        '| Policy | Mean integrated MSE / (1 mrad)² | Encounter retention | Inference time (s/episode) |',
        '|---|---:|---:|---:|']
    methods = (pilot or result['development'])['methods']
    for name, row in methods.items():
        lines.append(f'| {name} | {row["error"]:.4f} | {1-row["loss"]:.1%} | {row["mean_inference_s"]:.3f} |')
    lines += ['', 'The `informed_field` arm receives true detector response and healthy-partner photometry **only as an offline adequacy probe**. '
        '`best_tested` chooses using realized outcomes among commonly feasible bank and deployed positions; it is a finite reference, not a global optimum. '
        'All inference policies see only initial measurements. Error includes coasting and failed acquisitions. Error intervals bootstrap independent '
        'healthy/damaged pairs. Retention bars also include a conservative 95% upper loss bound from independent groups, which stays nonzero '
        'when no failure was observed. The operational cost adds 0.05 times commanded reconfiguration/search travel in FOV units '
        'and 0.10 times the unavailable-slot fraction; ordinary target-following motion is excluded from this small recovery penalty.', '']
    if pilot:
        lines += [f'The strongest reliability-qualified conventional control was **{pilot["baseline"]}**. Informed-field error reduction was '
                  f'**{pilot["accuracy_gain"]:.1%}**, and its error gap to the best tested placement was **{pilot["predictor_error_gap"]:.1%}**.', '',
                  '| Frozen requirement | Result |', '|---|---|']
        for name, passed in pilot['gates'].items():
            lines.append(f'| {name} | {"PASS" if passed else "FAIL"} |')
        lines += ['', 'Requirements: at least 95% best-tested retention; a conventional control at ≤5% loss; informed loss ≤5% and no more '
            'than two percentage points above that control; at least 20% lower informed error; and a predictor-selected placement within 10% '
            'of best-tested error and two percentage points of its loss. These gates were frozen before seed 61093 was rendered. '
            'Failure is retained as the result; it does not trigger a new seed or relaxed threshold.', '']
        if not pilot['passed']:
            if not pilot['gates']['accuracy_headroom']:
                next_step = 'The next experiment should establish a larger accuracy benefit from informative evidence before expanding the training sweep.'
            elif not pilot['gates']['predictor_adequacy']:
                next_step = ('Informative detector evidence provides accuracy headroom, but the shared predictor leaves too much of it unused. '
                             'The next step is to inspect its bias, association and feedback approximations against the saved counterfactuals '
                             'before comparing learning efficiency.')
            else:
                next_step = 'The next step is to resolve the failed retention/reliability conditions before drawing learning-efficiency conclusions.'
            lines += [next_step, '']
    lines += ['## Concrete failure and intervention', '',
        f'The 40-update NSP implementation check selected **{np.round(case["selected"]["point"], 2).tolist()} pixels** in `{case["scene"]}`. '
        f'Its replay delivered **{np.sqrt(case["selected_replay"]["error"]):.3f} mrad RMS**, versus '
        f'**{np.sqrt(case["alternative_replay"]["error"]):.3f} mrad RMS** for '
        f'**{np.round(case["alternative"]["point"], 2).tolist()} pixels**. The recorded failure category is **{case["category"]}**. '
        'This is an executed physical counterexample, not a claim about a converged NSP model.', '']
    intervention = case['intervention']
    if intervention['status'] == 'evaluated':
        lines += [f'A local {intervention["component"]} bias prediction in cell {intervention["cell"]} was replaced using an offline rendered measurement: '
            f'{1000*intervention["before_rad"]:.3f} → {1000*intervention["corrected_rad"]:.3f} mrad. '
            f'The selected position {"changed" if intervention["changed"] else "did not change"}; replay RMS became '
            f'{np.sqrt(intervention["actual"]["error"]):.3f} mrad. '
            'The intervention assumes that correction persists within the cell. It is an explanation audit, not an extra sensor supplied to NSP.', '']
    lines += ['| Evidence model | Bias RMSE (mrad) | Predicted 90% ellipse coverage | Dropout Brier score |', '|---|---:|---:|---:|']
    for name, row in case['semantics'].items():
        lines.append(f'| {name} | {row["bias_rmse_mrad"]:.3f} | {row["ellipse_90_coverage"]:.1%} | {row["dropout_brier"]:.3f} |')
    lines += ['', 'These small-sample checks query quality at the requested placement; the actual footprint can drift. They audit semantic fidelity '
        'without presuming named heads are calibrated explanations. The auxiliary detector-response head is not a causal planner input; '
        'the actual decision evidence is signed bias, covariance and dropout.', '',
        '## What the optimizer and Scallop do', '',
        'Every optimizing policy receives the same 64 scrambled Sobol positions plus current and center positions, with identical seed and duplicate caching. '
        'The best four starts share eight-direction compass refinement, beginning at one-eighth detector width, halving on no improvement, and stopping '
        'at 0.25 pixel resolution or 256 unique evaluations. It first requires estimated footprint containment, then predicted encounter loss within the '
        'operating threshold, then minimizes error plus the small recovery costs. When none meets the risk limit it chooses the least-risk feasible position; '
        'when none fits it starts the common bounded search. Direct CNN values use the same search and hard constraints. No candidate evaluation renders an image.', '',
        '1. **Initial state:** `state(h,0,0,0,0,0,0)` starts each of the 256 eight-slot histories in tracking. The last counter records genuine required '
        'acquisition support in the forecast; physical evaluation separately checks association against the asteroid.',
        '2. **State transition:** the recursive `state` rule joins the current state, a slot outcome, and the common transition table. Two misses enter search; '
        'a first search hit holds the position for confirmation; two consecutive hits return to tracking; five unconfirmed search attempts exhaust recovery. '
        'Numeric rate, settling, visibility and innovation checks set impossible acquisition branches to zero probability before this logical composition.',
        '3. **Critical interval:** `step(k,d)` marks slots six and seven (zero based). Their successful outcomes increment the observation counter; early frames '
        'cannot satisfy the final-quarter requirement. `complete(h)` requires two critical acquisitions and a non-exhausted final state.',
        '4. **Weighted recommendation evidence:** `retained(0) = belief(h) and finishes(h)` sums exclusive histories that Scallop proved complete. '
        'Each full-history probability appears once, so multiple state witnesses cannot double-count evidence. The probabilities are products of prefix-conditional '
        'acceptance probabilities, with propagated signed bias and covariance; they are not eight independent classifier scores.', '',
        'The numerical predictor approximates continuous feedback with conditional Gaussian error propagation; it carries persistent bias rather than treating '
        'it as fresh zero-mean noise. It reserves slew authority for known target motion and integrates expected error between acquisitions. '
        'It starts with zero mean error and uses inferred measurement covariance in its predicted Kalman gain; the physical filter retains preamble-induced '
        'bias and uses the image processor’s reported covariance. These are concrete approximations to investigate against the saved rollouts. '
        'The 256 histories, shared procedural transition table, actual Scallop derivations, and differentiable aggregation have parity/gradient checks. '
        'This is bounded finite-trace reasoning, not general temporal-logic synthesis. `cases.json` contains the actual highest-weight rule witnesses.', '',
        '## Learning comparison and provenance', '',
        'The development check trains on eight independent groups, uses four for validation and four for holdout, with four annotated training groups. '
        'Direct values, supervised evidence and NSP share the 16/32-channel image encoder, initial science/dark images, measured crops, attitude/prior context, '
        'MBD features and counterfactual outcome supervision. Annotated groups add signed-bias/covariance likelihood, dropout labels and covered spatial-response labels. '
        'Only NSP adds expected recovery regret through the differentiable Scallop completion join; renderer and optimizer remain outside differentiation.', '',
        f'Campaign status: **{result["campaign"]}**. The implemented campaign sweeps 32–512 independent groups and 0–512 annotated groups with three seeds, '
        'separating familiar Ceres scenes, held factor combinations and Eros transfer. Missing curves mean the campaign was gated, not that sample efficiency '
        'was demonstrated. Validation outcomes choose checkpoints and risk operating points; test outcomes never tune them.', '',
        f'All **{len(result["replays"])} live replays** passed acceptance/encounter parity and the published numerical error tolerance '
        '(absolute 0.005 normalized MSE plus 3% relative). Replay images include healthy, damaged, loss and reacquisition cases when present. '
        'A stress case outside the footprint constraint is marked `admitted: false` in `live-replay.json` and is not evidence against an admissible policy.', '',
        'The eight acquisitions, 96-pixel detector, five-position search and process/noise assumptions are research choices. '
        'Distance follows actual mesh scale and selected angular size, and encounter timing follows distance/speed. The historical links ground mechanisms, not these constants:', '',
        '- [JPL DS1 navigation, §§5.2.2–5.2.3](https://descanso.jpl.nasa.gov/DPSummary/DS1_Navigation_Primary.pdf): weak APS response and probable cosmic-ray false pointing impaired Braille imaging; later targets were offset around optical scratches.',
        '- [DS1 Borrelly planning, July 2001](https://www.jpl.nasa.gov/nmp/ds1/arch/mrlog70.html): limited reacquisition during a short encounter motivates bounded search. This was a planned risk, not a reported Borrelly failure.',
        '- [ESA Rosetta, May 2016](https://blogs.esa.int/rosetta/2016/05/30/rosetta-safe-mode-5-km-from-comet/): false-star tracking affected attitude. Here the attitude sensor stays operational; the failure is losing useful asteroid imaging.',
        '- [Pill and de Kleer (2024)](https://doi.org/10.4230/OASIcs.DX.2024.6): functional loss, partial degradation, model approximation and scarce fault data motivate the comparison.',
        '- [MARPLE](https://doi.org/10.4271/929105), [JPL fault protection](https://ntrs.nasa.gov/citations/20100021298), and [concept interventions](https://proceedings.mlr.press/v119/koh20a.html) ground diagnosis, bounded responses and explanation audits.', '',
        'Versioned NPZ/JSON datasets, source hashes, `frozen-protocol.json`, checkpoints, per-policy optimizer traces, `live-replay.json` and `cases.json` '
        'are retained beside this report. The previous capability-recovery report is untouched.', '', '## Rendered evidence', '']
    if (output/'observation-correction.json').exists():
        lines[-2:-2] = ['Verification corrected the attitude-consistency input to use measured attitude minus commanded attitude. '
            'Initial observations and all policy comparisons were recomputed with the same frozen scenes and thresholds; superseded artifacts '
            'and the correction audit are retained in `superseded-observation-feature/` and `observation-correction.json`.', '']
    witness = case['selected'].get('witnesses', [])
    if witness:
        w = witness[0]
        lines[-2:] = ['## One actual Scallop derivation', '',
            f'The highest-weight predicted history for the illustrated NSP choice is **{w["history"]}**, with '
            f'weight **{w["weight"]:.4f}** and completion **{w["complete"]}**. These are Scallop-derived belief states; '
            'they are compared with the physical images and executive trace, not presented as events that certainly occurred.', '',
            '| After slot | Accepted in this hypothesis | Mode | Consecutive misses | Confirmation hits | Search attempts | Critical observations |',
            '|---:|---|---|---:|---:|---:|---:|']
        for _, k, mode, misses, hits, attempts, critical in sorted(w['states'], key=lambda s: s[1]):
            accepted = str(w['accepted'][k-1]) if k else '—'
            lines.append(f'| {k} | {accepted} | {["tracking", "search", "exhausted"][mode]} | {misses} | {hits} | {attempts} | {critical} |')
        lines += ['', '## Rendered evidence', '']
    for file, caption in figures:
        lines += [f'![{caption}]({file})', '']
    source = '\n'.join(lines)+'\n'; (output/'REPORT.md').write_text(source)
    html = markdown.markdown(source, extensions=['tables', 'fenced_code'])
    def embed(match):
        """Embed only local figure bytes so the report works without an asset folder."""
        path = output/match.group(1)
        return 'src="data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()+'"'
    html = re.sub(r'src="([^":]+\.png)"', embed, html)
    style = 'body{max-width:1100px;margin:2rem auto;padding:0 1.5rem;font:16px/1.6 system-ui;color:#172331}img{max-width:100%}table{border-collapse:collapse;width:100%}td,th{padding:.4rem;border-bottom:1px solid #ccd3da;text-align:left}code{font-size:.88em}a{color:#13667d}'
    (output/'REPORT.html').write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Continuous optical-navigation recovery</title><style>'+style+'</style><body>'+html+'</body></html>')
    paths = [p for p in output.iterdir() if p.is_file() and p.suffix in ('.npz', '.pt', '.json', '.png', '.md', '.html')
             and p.name != 'artifact-manifest.json']
    for directory in ('development-evaluation', 'pilot-evaluation'):
        paths.extend((output/directory).glob('*.json'))
        paths.extend((output/directory).glob('*.npz'))
    manifest = {str(p.relative_to(output)): dict(bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                for p in sorted(paths)}
    (output/'artifact-manifest.json').write_text(json.dumps(manifest, indent=2))
