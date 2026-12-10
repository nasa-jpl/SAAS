"""Reusable spacecraft models and an optional full flyby composition."""

from importlib import import_module

_EXPORTS = {
    "FlybyRunConfig": ".flyby_sim",
    "run_flyby": ".flyby_sim",
    "MissionPhaseConfig": ".nodes.mission.mission_phase",
    "phase_for_anomaly": ".nodes.mission.mission_phase",
    "apply_fault_scenario": ".faults.scenarios",
    "list_fault_scenarios": ".faults.scenarios",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    """Load public flyby helpers only when requested, keeping node imports small."""
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(_EXPORTS[name], __name__), name)
    globals()[name] = value
    return value
