"""Thermal-history RWA feasibility study, independent of the full flyby machinery."""

from .simulation import StudyConfig, simulate_batch


def run_feasibility(*args, **kwargs):
    """Run the study, importing learning and plotting dependencies only on demand."""
    from .experiment import run_feasibility as run
    return run(*args, **kwargs)


__all__ = ["StudyConfig", "simulate_batch", "run_feasibility"]
