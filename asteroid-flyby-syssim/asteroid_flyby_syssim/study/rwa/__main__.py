"""Rich terminal entry point for the bounded RWA demonstration and feasibility run."""

import argparse
from dataclasses import replace
from datetime import datetime

from .experiment import run_demo, run_feasibility, smoke_config
from .simulation import StudyConfig


def main():
    """Parse the small research interface and write products outside the source tree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("demo", "feasibility"))
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--friction-regime", choices=("persistent", "speed_activated"), default="persistent")
    parser.add_argument("--task-amplitude", type=float, default=.15, help="Post-decision reference amplitude coefficient, in radians")
    parser.add_argument("--output-dir", default=f"/mnt/data1/saas-workdir/reports/rwa-study/{datetime.now():%Y%m%d-%H%M%S}")
    args = parser.parse_args()
    config = replace(smoke_config() if args.smoke else StudyConfig(),
                     friction_regime=args.friction_regime, task_amplitude=args.task_amplitude)
    if args.command == "demo":
        run_demo(output_dir=args.output_dir, seed=args.seed, config=config)
    else:
        run_feasibility(output_dir=args.output_dir, seed=args.seed, config=config, device=args.device)


if __name__ == "__main__":
    main()
