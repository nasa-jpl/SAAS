"""Run the rotating-Eros physical flyby with its nominal command sequence."""

from __future__ import annotations

from dataclasses import dataclass, field

import tyro

from .faults.scenarios import FaultScenarioParameters
from .flyby_sim import FlybyRunConfig, run_flyby
from .scenario import require_shape_asset, vision_config


@dataclass
class CliArgs:
    """Configure the flyby experiment and optional injected-fault scenario."""

    run: FlybyRunConfig = field(default_factory=vision_config)
    fault_scenario: str = "none"
    """Named fault scenario to apply. Use 'none' for a nominal run."""
    fault_parameters: FaultScenarioParameters = field(
        default_factory=FaultScenarioParameters
    )


def main() -> int:
    """Run the configured flyby simulation."""
    args = tyro.cli(CliArgs)
    require_shape_asset(args.run)
    artifacts = run_flyby(
        args.run,
        fault_scenario=args.fault_scenario,
        fault_parameters=args.fault_parameters,
    )

    print(f"Output directory: {artifacts.output_dir}")
    print(
        "Trajectory animation: "
        + (str(artifacts.trajectory_animation) if artifacts.trajectory_animation else "disabled")
    )
    print(f"Timeseries CSV: {artifacts.log_csv}")
    print(f"Timeseries NPZ: {artifacts.log_npz}")
    print(f"Metrics JSON: {artifacts.output_dir / 'metrics.json'}")
    print(f"Fault truth CSV: {artifacts.output_dir / 'fault_truth.csv'}")
    if artifacts.rendered_video is not None:
        print(f"Rendered video: {artifacts.rendered_video}")
    else:
        print("Rendered video: disabled")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
