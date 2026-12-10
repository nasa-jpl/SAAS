"""Reproducible feasibility experiment, paired evaluation and compact artifacts."""

from dataclasses import asdict, replace
from datetime import datetime
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from rich.console import Console
from rich.table import Table

from .diagnosis import calibrate_residuals, diagnose, threshold_status
from .learning import train
from .logic import RecoveryPolicy, TemporalMonitor, UNAVAILABLE
from .simulation import CHANNELS, FAMILIES, StudyConfig, simulate_batch


def save_json(path, value):
    """Write portable JSON, mapping nonfinite diagnostic times to null."""
    def clean(item):
        """Convert nested NumPy values and missing scalar results to JSON types."""
        if isinstance(item, dict):
            return {str(k): clean(v) for k, v in item.items()}
        if isinstance(item, (list, tuple, np.ndarray)):
            return [clean(v) for v in item]
        if isinstance(item, (float, np.floating)):
            return float(item) if np.isfinite(item) else None
        if isinstance(item, (np.integer, np.bool_)):
            return item.item()
        return item
    path.write_text(json.dumps(clean(value), indent=2) + "\n")


def smoke_config():
    """Keep the same physical task while reducing episodes, seeds and optimization."""
    return replace(StudyConfig(), train_episodes=32, validation_episodes=16,
                   test_episodes=16, stress_episodes=8, training_seeds=(0,),
                   updates=20, training_seconds=12.)


def wilson(successes, n):
    """Return a 95% Wilson interval with episodes, not telemetry ticks, as trials."""
    if n == 0:
        return [float("nan"), float("nan")]
    z = 1.96
    p = successes / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    width = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [center - width, center + width]


def policy_support(policy, model_status, risk=None, *, device="cpu"):
    """Evaluate the common policy with learned evidence present or explicitly absent."""
    n = len(model_status)
    worlds = np.zeros((n, 3), dtype=np.float32)
    if risk is None:
        worlds[:, 2] = 1.
    else:
        worlds[:, 0], worlds[:, 1] = 1. - risk, risk
    with torch.no_grad():
        return policy(torch.tensor(worlds, device=device), model_status).cpu().numpy()[:, 1]


def action_cost(success, actions):
    """Assign ten units to task failure and one unit to a configuration change."""
    return 10. * (~success[np.arange(len(actions)), actions]) + actions


def operating_point(success, support):
    """Choose a decision threshold on validation cost, preferring 0.5 on a tie."""
    thresholds = np.linspace(.05, .95, 19)
    costs = [action_cost(success, (support > value).astype(int)).mean() for value in thresholds]
    best = min(range(len(thresholds)), key=lambda i: (costs[i], abs(thresholds[i] - .5)))
    return float(thresholds[best])


def metrics(batch, actions):
    """Report paired task, action and physical outcomes overall and by episode family."""
    result = {}
    chosen_success = batch.success[np.arange(len(actions)), actions]
    for name, mask in [("all", np.ones(len(actions), dtype=bool))] + [
            (name, batch.parameters.family == i) for i, name in enumerate(FAMILIES)]:
        n = int(mask.sum())
        if not n:
            continue
        ok = chosen_success[mask]
        selected = actions[mask]
        keep_ok = batch.success[mask, 0]
        unsafe = (selected == 0) & ~keep_ok
        unnecessary = (selected == 1) & keep_ok
        row = {"episodes": n, "success": float(ok.mean()), "success_ci95": wilson(ok.sum(), n),
               "unsafe_keep": float(unsafe.mean()), "unsafe_keep_ci95": wilson(unsafe.sum(), n),
               "unnecessary_transfer": float(unnecessary.mean()),
               "unnecessary_transfer_ci95": wilson(unnecessary.sum(), n),
               "healthy_false_transfer": float(unnecessary.sum() / keep_ok.sum()) if keep_ok.any() else None,
               "transfer_rate": float(selected.mean()),
               "cost": float(action_cost(batch.success, actions)[mask].mean())}
        for key, values in batch.metrics.items():
            row[key] = float(values[mask][np.arange(n), selected].mean())
        result[name] = row
    return result


def reliability(risk, success):
    """Calibrate primary continuation risk against the actual finite-trace outcome."""
    unsafe = ~success[:, 0]
    bins = []
    for lo, hi in zip(np.linspace(0, 1, 6)[:-1], np.linspace(0, 1, 6)[1:]):
        mask = (risk >= lo) & (risk < hi if hi < 1 else risk <= hi)
        if mask.any():
            bins.append({"count": int(mask.sum()), "mean_risk": float(risk[mask].mean()),
                         "failure_frequency": float(unsafe[mask].mean())})
    return {"brier": float(np.mean((risk - unsafe) ** 2)), "bins": bins}


def paired_cost_interval(batch, a, b, seed):
    """Bootstrap a paired cost difference across independent episodes."""
    difference = action_cost(batch.success, b) - action_cost(batch.success, a)
    rng = np.random.default_rng(seed)
    boot = difference[rng.integers(len(a), size=(2000, len(a)))].mean(axis=1)
    return {"mean": float(difference.mean()), "ci95": np.quantile(boot, [.025, .975]).tolist()}


def save_batch(path, batch):
    """Save sensor data separately named from truth and simulator-only parameters."""
    np.savez_compressed(path, time=batch.time, observations=batch.observations,
                        truth=batch.truth, success=batch.success, channels=np.array(CHANNELS),
                        **{f"parameter_{k}": v for k, v in asdict(batch.parameters).items()},
                        **batch.metrics)


def plot_results(output, demo, models, risks, results):
    """Export representative trajectories, learning curves, calibration and tradeoffs."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 3, figsize=(13, 10), sharex=True)
    for i, name in enumerate(FAMILIES):
        axes[i, 0].plot(demo.time, demo.truth[i, :, 0, 4], label="housing")
        axes[i, 0].plot(demo.time, demo.truth[i, :, 0, 6], label="bearing (audit)")
        axes[i, 0].set_ylabel(f"{name.replace('_', ' ')}\nTemperature [C]")
        axes[i, 1].plot(demo.time, demo.truth[i, :, 0, 8], label="damage (audit)")
        axes[i, 1].set_ylabel("Hidden damage")
        for action, label in enumerate(("keep", "transfer")):
            error = np.rad2deg(demo.truth[i, :, action, 0] - demo.observations[i, :, action, 8])
            axes[i, 2].plot(demo.time, error, label=label)
        axes[i, 2].set_ylabel("Tracking error [deg]")
        for ax in axes[i]:
            ax.axvline(demo.config.decision, color="k", ls=":", alpha=.5)
            ax.grid(alpha=.2)
    for ax in axes[0]:
        ax.legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("Time [s]")
    fig.tight_layout()
    fig.savefig(output / "trajectories.png", dpi=140)
    plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for model in models:
        axes[0].plot([r["update"] for r in model.curve], [r["validation_loss"] for r in model.curve], label=str(model.seed))
    axes[0].set(xlabel="Update", ylabel="Validation recovery loss")
    axes[0].legend(title="Seed")
    for seed, row in risks.items():
        bins = row["bins"]
        axes[1].plot([b["mean_risk"] for b in bins], [b["failure_frequency"] for b in bins], "o-", label=str(seed))
    axes[1].plot([0, 1], [0, 1], "k:")
    axes[1].set(xlabel="Predicted primary failure risk", ylabel="Observed failure frequency")
    for name, points in results["test_threshold_curves"].items():
        axes[2].plot([p["healthy_false_transfer"] for p in points],
                     [p["unsafe_keep"] for p in points], ".-", label=name)
    axes[2].set(xlabel="Transfer rate on keep-success episodes", ylabel="Unsafe keep / all episodes")
    axes[2].legend(fontsize=7)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.tight_layout()
    fig.savefig(output / "learning_and_tradeoffs.png", dpi=140)
    plt.close(fig)


def run_demo(*, output_dir, seed=0, config=None, console=None):
    """Show the four physical contrasts, including coasting during the 0.5 s transfer."""
    console = console or Console()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    batch = simulate_batch(4, seed, config=config, fixed=True)
    save_batch(output / "demo.npz", batch)
    table = Table(title="Physical gate: fixed representative episodes")
    for column in ("Case", "Keep succeeds", "Transfer succeeds", "Keep peak [deg]", "Transfer peak [deg]"):
        table.add_column(column)
    for i, name in enumerate(FAMILIES):
        table.add_row(name, str(bool(batch.success[i, 0])), str(bool(batch.success[i, 1])),
                      f"{batch.metrics['peak_error_deg'][i, 0]:.3f}", f"{batch.metrics['peak_error_deg'][i, 1]:.3f}")
    console.print(table)
    return batch


def run_feasibility(*, output_dir=None, seed=2026, config=None, device="cpu", console=None):
    """Run physical gates, train/validate once, then evaluate untouched held-out sets."""
    cfg = config or StudyConfig()
    output = Path(output_dir or f"/mnt/data1/saas-workdir/reports/rwa-study/{datetime.now():%Y%m%d-%H%M%S}")
    output.mkdir(parents=True, exist_ok=False)
    console = console or Console(record=True)
    torch.set_num_threads(1)
    start = perf_counter()
    save_json(output / "config.json", {**asdict(cfg), "seed": seed, "device": device,
                                       "channels": CHANNELS, "families": FAMILIES,
                                       "split_seeds": {name: seed + i * 1009 for i, name in enumerate(
                                           ("train", "validation", "test", "bearing_lag", "double_pulse"))}})
    demo = run_demo(output_dir=output, seed=seed, config=cfg, console=console)
    if not np.array_equal(demo.success, [[False, True], [True, True], [False, True], [True, True]]):
        raise RuntimeError("Representative physical contrast failed; do not train")
    console.print("[cyan]Generating independent paired episodes; freezing the physical design.[/cyan]")
    names = ("train", "validation", "test", "bearing_lag", "double_pulse")
    sizes = (cfg.train_episodes, cfg.validation_episodes, cfg.test_episodes, cfg.stress_episodes, cfg.stress_episodes)
    batches = {name: simulate_batch(n, seed + i * 1009, config=cfg,
                                   stress=name if i >= 3 else None) for i, (name, n) in enumerate(zip(names, sizes))}
    for name, batch in batches.items():
        save_batch(output / f"{name}.npz", batch)
    no_solution = {name: int((~batch.success.any(axis=1)).sum()) for name, batch in batches.items()}
    save_json(output / "physical_gate.json", {"no_successful_action": no_solution,
                                              "keep_success": {name: batch.success[:, 0].mean() for name, batch in batches.items()}})
    if any(no_solution.values()):
        raise RuntimeError(f"Physical feasibility gate failed: {no_solution}; no episodes were excluded")
    train_batch, validation = batches["train"], batches["validation"]
    calibration = calibrate_residuals(train_batch.prefix(), np.isin(train_batch.parameters.family, [1, 3]),
                                      train_batch.parameters.family == 3)
    monitor, policy = TemporalMonitor(), RecoveryPolicy()
    evidence, model_seconds = {}, {}
    for name in names:
        if name == "train":
            continue  # Model traces do not supervise the GRU; avoid unused search work.
        console.print(f"[cyan]Canonical diagnosis: {name}, {len(batches[name].success)} histories.[/cyan]")
        began = perf_counter()
        evidence[name] = diagnose(batches[name].prefix(), calibration, monitor=monitor)
        model_seconds[name] = perf_counter() - began
    factors = [.5, 1., 2., 4., 8., 16., 32., 64.]
    val_status = [threshold_status(validation.prefix(), evidence["validation"], f, monitor=monitor) for f in factors]
    val_costs = [action_cost(validation.success, (policy_support(policy, status) > .5).astype(int)).mean() for status in val_status]
    selected = min(range(len(factors)), key=lambda i: (val_costs[i], abs(np.log(factors[i]))))
    factor = factors[selected]
    status = {name: (val_status[selected] if name == "validation" else threshold_status(
        batches[name].prefix(), ev, factor, monitor=monitor)) for name, ev in evidence.items()}
    save_json(output / "calibration.json", {**asdict(calibration), "model_tolerance_factor": factor,
                                            "validation_factors": factors, "validation_costs": val_costs})
    results = {"model_seconds": model_seconds, "sets": {}, "test_threshold_curves": {},
               "calibration": asdict(calibration), "model_tolerance_factor": factor,
               "detection": {}, "decision_time_s": cfg.decision}
    for name, ev in evidence.items():
        _, selected_facts = monitor.evaluate(batches[name].prefix()[..., 4],
            np.where(np.isfinite(ev.scores[..., 0]), np.where(ev.scores[..., 0] > factor, 1, 0), 2), ev.informative)
        detected = selected_facts["impaired"]
        first = np.where(detected.any(axis=1), detected.argmax(axis=1), np.nan)
        p = batches[name].parameters
        onset = np.where(p.family == 2, p.friction_start, np.where(p.family < 2, p.heat_start[:, 0], np.nan))
        results["detection"][name] = {"first_confirmed_model_s": first,
                                      "model_delay_from_injected_onset_s": first - onset,
                                      "learned_evaluation_time_s": cfg.decision,
                                      "interval_coverage": ev.coverage[:, 1:].mean(axis=(0, 1)),
                                      "median_frame_latency_ms": np.median(ev.latency_ms),
                                      "p95_frame_latency_ms": np.quantile(ev.latency_ms, .95)}
        np.savez_compressed(output / f"{name}_evidence.npz", raw_status=ev.raw_status,
                            thermal_status=ev.thermal_status, scores=ev.scores, coverage=ev.coverage,
                            informative=ev.informative, selected_status=status[name],
                            **selected_facts)
    evaluated = ("test", "bearing_lag", "double_pulse")
    a_actions = {}
    for name in evaluated:
        batch = batches[name]
        a_actions[name] = (policy_support(policy, status[name]) > .5).astype(int)
        results["sets"][name] = {"A": metrics(batch, a_actions[name]),
                                  "always_keep": metrics(batch, np.zeros(len(batch.success), dtype=int)),
                                  "always_transfer": metrics(batch, np.ones(len(batch.success), dtype=int)), "seeds": {}}
    # Test curves are descriptive only; all selected operating points used validation.
    test = batches["test"]
    results["test_threshold_curves"]["A"] = [
        {"threshold": f, **metrics(test, (policy_support(policy, threshold_status(
            test.prefix(), evidence["test"], f, monitor=monitor)) > .5).astype(int))["all"]} for f in factors]
    models, risks = [], {}
    for training_seed in cfg.training_seeds:
        console.print(f"[cyan]Training fixed GRU, initialization {training_seed}.[/cyan]")
        model = train(train_batch.prefix(), train_batch.success, validation.prefix(), validation.success,
                      config=cfg, seed=training_seed, policy=policy, device=device)
        models.append(model)
        console.print(f"  {model.curve[-1]['update']} updates in {model.seconds:.1f} s; best validation loss {min(r['validation_loss'] for r in model.curve):.4f}")
        torch.save({"state_dict": model.model.state_dict(), "mean": model.mean, "scale": model.scale,
                    "channels": CHANNELS, "config": asdict(cfg), "seed": training_seed}, output / f"gru_{training_seed}.pt")
        save_json(output / f"learning_{training_seed}.json", model.curve)
        val_risk = model.predict(validation.prefix(), device=device)
        thresholds = {arm: operating_point(validation.success, policy_support(policy,
                      status["validation"] if arm == "B" else np.full(len(val_risk), UNAVAILABLE), val_risk, device=device))
                      for arm in ("B", "C")}
        for name in evaluated:
            batch = batches[name]
            began = perf_counter()
            risk = model.predict(batch.prefix(), device=device)
            neural_ms = 1000. * (perf_counter() - began) / len(risk)
            row = {"thresholds": thresholds, "risk_calibration": reliability(risk, batch.success),
                   "neural_batch_ms_per_episode": neural_ms, "training_seconds": model.seconds}
            audit = {"risk": risk, "A_action": a_actions[name]}
            for arm in ("B", "C"):
                context = status[name] if arm == "B" else np.full(len(risk), UNAVAILABLE)
                began = perf_counter()
                support = policy_support(policy, context, risk, device=device)
                row[f"{arm}_policy_ms_per_episode"] = 1000. * (perf_counter() - began) / len(risk)
                action = (support > thresholds[arm]).astype(int)
                row[arm] = metrics(batch, action)
                row[f"{arm}_minus_A_cost"] = paired_cost_interval(batch, a_actions[name], action, training_seed)
                audit[f"{arm}_support"], audit[f"{arm}_action"] = support, action
                if name == "test":
                    # Keep thresholds below one: a deterministic model transfer
                    # route has unit support and must survive a neural-risk sweep.
                    points = [{"threshold": value, **metrics(batch, (support > value).astype(int))["all"]}
                              for value in np.linspace(0., 1., 21, endpoint=False)]
                    results["test_threshold_curves"][f"{arm}/{training_seed}"] = points
                    # This descriptive matched-false-transfer comparison never selects the deployed threshold.
                    target = results["sets"][name]["A"]["all"]["healthy_false_transfer"]
                    row[f"{arm}_matched_false_transfer"] = min(points, key=lambda r: (
                        abs(r["healthy_false_transfer"] - target), r["unsafe_keep"]))
            np.savez_compressed(output / f"{name}_predictions_{training_seed}.npz", **audit)
            results["sets"][name]["seeds"][training_seed] = row
            if name == "test":
                risks[training_seed] = row["risk_calibration"]
    results["elapsed_seconds_before_plotting"] = perf_counter() - start
    plot_results(output, demo, models, risks, results)
    results["elapsed_seconds"] = perf_counter() - start
    save_json(output / "results.json", results)
    table = Table(title="Held-out episode outcomes (selected on validation)")
    for column in ("Set", "Arm / seed", "Success", "Unsafe keep", "Unneeded transfer", "Cost"):
        table.add_column(column)
    report_rows = []
    for name in evaluated:
        rows = [(arm, results["sets"][name][arm]["all"]) for arm in ("A", "always_keep", "always_transfer")]
        rows += [(f"{arm}/{s}", row[arm]["all"]) for s, row in results["sets"][name]["seeds"].items() for arm in ("B", "C")]
        for arm, r in rows:
            table.add_row(name, arm, f"{r['success']:.1%}", f"{r['unsafe_keep']:.1%}",
                          f"{r['unnecessary_transfer']:.1%}", f"{r['cost']:.3f}")
            report_rows.append(f"| {name} | {arm} | {r['success']:.1%} | {r['unsafe_keep']:.1%} | {r['unnecessary_transfer']:.1%} | {r['cost']:.3f} |")
    console.print(table)
    console.print(f"[green]Completed in {results['elapsed_seconds']:.1f} s. Artifacts: {output}[/green]")
    report = ("# RWA feasibility study\n\n"
              f"Damage-to-friction regime: `{cfg.friction_regime}`.\n\n"
              "Paired one-axis/two-wheel simulations, with a decision at 120 s and a 0.5 s transfer interruption. "
              "The accelerated degradation law is illustrative; this is not hardware validation. "
              "All configurations use the same Scallop policy. A uses canonical constraint suspension, B adds learned risk, "
              "and C uses the same learned risk with model evidence unavailable. A+ and architecture comparisons are deferred.\n\n"
              "The physical gate passed for every episode: at least one action satisfies the complete finite-trace task. "
              "Normalization and residual envelopes use training only; model tolerances, neural thresholds and checkpoints use validation only. "
              "Held-out stress sets change bearing lag and pulse shape. No scenario is excluded for having an inconvenient outcome.\n\n"
              "| Set | Arm / seed | Success | Unsafe keep | Unneeded transfer | Cost |\n"
              "|---|---|---:|---:|---:|---:|\n" + "\n".join(report_rows) + "\n\n"
              "Unneeded transfer counts episodes where keep would succeed. Cost is ten per failed task plus one per transfer. "
              "Episode-level Wilson intervals, paired bootstrap cost differences, per-family results, coverage, timing, Brier scores "
              "and threshold curves are in `results.json`. Learned risk is evaluated only at the decision; this run does not "
              "establish an earlier neural detection time. The model's historical confirmation time is recorded separately.\n\n"
              "![Physical trajectories](trajectories.png)\n\n![Learning and thresholds](learning_and_tradeoffs.png)\n\n"
              "Recommendation support is not a calibrated survival probability. Risk calibration uses primary-action failure, "
              "not hidden damage. The experiment compares evidence sources within shared Scallop rules and does not isolate a "
              "Scallop or GRU architecture benefit. If A already recovers every required case with no unnecessary transfer, "
              "these data provide no incremental recovery advantage for B. OOD behavior and overlapping physical signatures "
              "must be studied before drawing broader conclusions.\n\n"
              f"Runtime: {results['elapsed_seconds']:.1f} s. Reproduction settings: `config.json`; training-only scales: `calibration.json`.\n")
    (output / "REPORT.md").write_text(report)
    if console.record:
        (output / "terminal.txt").write_text(console.export_text())
    return results
