"""Evaluate saved models and thresholds on a fresh episode seed without refitting.

This small confirmation run separates an adaptive scenario-development result
from a subsequent evaluation of its frozen design. It is still a test of the
specified simulator distribution, not external validation of the bearing model.
"""

import argparse
from dataclasses import fields
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from rich.console import Console
from rich.table import Table

from .diagnosis import ResidualCalibration, diagnose
from .experiment import metrics, paired_cost_interval, policy_support, save_batch, save_json
from .learning import LearnedEvidence, RiskGRU
from .logic import RecoveryPolicy, UNAVAILABLE
from .simulation import CHANNELS, StudyConfig, simulate_batch


def success_difference(success, a, b, *, seed=0):
    """Bootstrap the paired B-minus-A success gain across independent episodes."""
    index = np.arange(len(a))
    differences = success[index, b].astype(float) - success[index, a]
    rng = np.random.default_rng(seed)
    bootstrap = differences[rng.integers(len(a), size=(2000, len(a)))].mean(axis=1)
    return {"mean": float(differences.mean()), "ci95": np.quantile(bootstrap, [.025, .975])}


def run_confirmation(run_dir, output_dir, *, seed=88031, episodes=256):
    """Reuse saved normalization, weights and validation operating points verbatim."""
    torch.set_num_threads(1)
    console = Console(record=True)
    source, output = Path(run_dir), Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    settings = json.loads((source / "config.json").read_text())
    cfg = StudyConfig(**{f.name: settings[f.name] for f in fields(StudyConfig) if f.name in settings})
    calibration = json.loads((source / "calibration.json").read_text())
    prior = json.loads((source / "results.json").read_text())
    factor = calibration["model_tolerance_factor"]
    scale = ResidualCalibration(calibration["wheel"] * factor, calibration["thermal"] * factor)
    batch = simulate_batch(episodes, seed, config=cfg)
    save_batch(output / "confirmation.npz", batch)
    if not batch.success.any(axis=1).all():
        raise RuntimeError("Confirmation physical gate failed; no episodes were excluded")
    console.print(f"[cyan]Frozen confirmation: {episodes} episodes, seed {seed}.[/cyan]")
    evidence = diagnose(batch.prefix(), scale)
    policy = RecoveryPolicy()
    a = (policy_support(policy, evidence.status) > .5).astype(int)
    result = {"source_run": str(source.resolve()), "seed": seed, "episodes": episodes,
              "A": metrics(batch, a), "seeds": {}, "regime": cfg.friction_regime}
    np.savez_compressed(output / "model_evidence.npz", status=evidence.status,
                        scores=evidence.scores, raw_status=evidence.raw_status, **evidence.temporal)
    table = Table(title="Fresh episodes, frozen models and thresholds")
    for label in ("Arm / seed", "Success", "Unneeded transfer", "Gain versus A", "Cost"):
        table.add_column(label)
    a_metrics = result["A"]["all"]
    table.add_row("A", f"{a_metrics['success']:.1%}", f"{a_metrics['unnecessary_transfer']:.1%}", "—", f"{a_metrics['cost']:.3f}")
    for training_seed in cfg.training_seeds:
        # These are trusted local checkpoints produced by this study. Their NumPy
        # normalization arrays require the full PyTorch checkpoint loader.
        checkpoint = torch.load(source / f"gru_{training_seed}.pt", map_location="cpu", weights_only=False)
        if tuple(checkpoint["channels"]) != CHANNELS:
            raise ValueError("Saved checkpoint does not match the observable feature schema")
        model = RiskGRU(len(CHANNELS))
        model.load_state_dict(checkpoint["state_dict"])
        learned = LearnedEvidence(model, checkpoint["mean"], checkpoint["scale"], [], 0., training_seed)
        risk = learned.predict(batch.prefix())
        thresholds = prior["sets"]["test"]["seeds"][str(training_seed)]["thresholds"]
        row = {"thresholds": thresholds}
        saved = {"risk": risk, "A_action": a}
        for arm in ("B", "C"):
            context = evidence.status if arm == "B" else np.full(episodes, UNAVAILABLE)
            support = policy_support(policy, context, risk)
            action = (support > thresholds[arm]).astype(int)
            row[arm] = metrics(batch, action)
            row[f"{arm}_minus_A_success"] = success_difference(batch.success, a, action, seed=training_seed)
            row[f"{arm}_minus_A_cost"] = paired_cost_interval(batch, a, action, training_seed)
            saved[f"{arm}_action"], saved[f"{arm}_support"] = action, support
            m = row[arm]["all"]
            table.add_row(f"{arm}/{training_seed}", f"{m['success']:.1%}",
                          f"{m['unnecessary_transfer']:.1%}",
                          f"{row[f'{arm}_minus_A_success']['mean']:+.1%}", f"{m['cost']:.3f}")
        result["seeds"][training_seed] = row
        np.savez_compressed(output / f"predictions_{training_seed}.npz", **saved)
    result["seconds"] = perf_counter() - start
    save_json(output / "results.json", result)
    console.print(table)
    (output / "terminal.txt").write_text(console.export_text())
    return result


def main():
    """Expose an explicit source checkpoint directory and a new confirmation directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir")
    parser.add_argument("output_dir")
    parser.add_argument("--seed", type=int, default=88031)
    parser.add_argument("--episodes", type=int, default=256)
    args = parser.parse_args()
    run_confirmation(args.run_dir, args.output_dir, seed=args.seed, episodes=args.episodes)


if __name__ == "__main__":
    main()
