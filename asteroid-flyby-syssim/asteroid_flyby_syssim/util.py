"""Small, auditable output helpers for baseline qualification runs."""

from __future__ import annotations

import csv
import json
import shutil
import subprocess
import sys
from dataclasses import asdict, is_dataclass
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from syssim.core import Fault, NodeSystem

from .faults.catalog import provenance_manifest


def write_run_outputs(
    *,
    system: NodeSystem,
    artifacts: Any,
    cfg: Any,
    fault_scenario: str,
    fault_parameters: Any,
    syssim_log_dir: Path,
    faults: tuple[Fault, ...],
) -> dict[str, Any]:
    """Write the minimum evidence needed to reproduce and assess a run."""
    rows = read_telemetry_rows(artifacts.log_csv)
    definitions = [fault_definition(fault) for fault in faults]
    intervals = fault_active_intervals(system.get_fault_history())
    gravity = system.get_node("gravity")
    asteroid_radius_m = float(gravity._gravity_model.r0)
    metrics = compute_metrics(
        rows,
        cfg=cfg,
        fault_scenario=fault_scenario,
        fault_parameters=fault_parameters,
        fault_definitions=definitions,
        fault_intervals=intervals,
        asteroid_radius_m=asteroid_radius_m,
    )
    write_fault_truth(
        artifacts.output_dir / "fault_truth.csv",
        system.get_fault_history(),
        system.get_faults(),
    )
    write_json(artifacts.output_dir / "metrics.json", metrics)
    write_scenario_manifest(
        artifacts.output_dir / "scenario_manifest.json",
        cfg=cfg,
        fault_scenario=fault_scenario,
        fault_parameters=fault_parameters,
        fault_definitions=definitions,
        fault_intervals=intervals,
    )
    copy_syssim_fault_log(syssim_log_dir, artifacts.output_dir)
    return metrics


def fault_definition(fault: Fault) -> dict[str, Any]:
    metadata = getattr(fault, "metadata", None)
    schedule = getattr(fault, "schedule", None)
    return {
        "name": fault.name,
        "class": fault.__class__.__name__,
        "targets": [target.full_name for target in fault.targets],
        "metadata": asdict(metadata) if is_dataclass(metadata) else metadata,
        "schedule": asdict(schedule) if is_dataclass(schedule) else schedule,
        "children": [
            fault_definition(child) for child in getattr(fault, "children", ())
        ],
    }


def _series(rows: list[dict[str, float | str]], key: str) -> np.ndarray:
    return np.asarray([float(row[key]) for row in rows], dtype=float)


def _first_time(times: np.ndarray, mask: np.ndarray) -> float | None:
    indices = np.flatnonzero(mask)
    return None if not len(indices) else float(times[indices[0]])


def _summary(values: np.ndarray) -> dict[str, float | None]:
    finite = values[np.isfinite(values)]
    return {
        "min": None if not len(finite) else float(np.min(finite)),
        "max": None if not len(finite) else float(np.max(finite)),
        "mean": None if not len(finite) else float(np.mean(finite)),
    }


def compute_metrics(
    rows: list[dict[str, float | str]],
    *,
    cfg: Any,
    fault_scenario: str,
    fault_parameters: Any,
    fault_definitions: list[dict[str, Any]],
    fault_intervals: dict[str, list[dict[str, float | None]]],
    asteroid_radius_m: float,
) -> dict[str, Any]:
    """Summarize physical mission outcomes; fault truth is retained only for audit."""
    if not rows:
        raise RuntimeError("The recorder produced no telemetry")
    time = _series(rows, "t")
    dt = float(np.median(np.diff(time))) if len(time) > 1 else float(cfg.sim.dt_s)
    position = np.asarray(
        [[float(row[f"r{axis}"]) for axis in "xyz"] for row in rows], dtype=float
    )
    ranges = np.linalg.norm(position, axis=1)
    closest_index = int(np.argmin(ranges))

    fine_acquired = _series(rows, "fine_acquired") >= 0.5
    target_error = _series(rows, "target_error_deg")
    normal_mode = np.asarray([row["command_mode"] == "fine_track" for row in rows])
    tracking = fine_acquired & normal_mode
    tracking_errors = target_error[tracking]
    tracking_acquisition_time = _first_time(time, tracking)

    science_opportunity = _series(rows, "science_opportunity_s")
    effective_science = _series(rows, "effective_science_s")
    science_window = science_opportunity > 0.0
    total_science_opportunity_s = float(np.sum(science_opportunity))
    effective_science_s = float(np.sum(effective_science))
    science_smear = _series(rows, "science_smear_pixels")

    wheel_momentum_fraction = np.column_stack(
        [_series(rows, f"wheel_momentum_fraction_{i}") for i in range(4)]
    )
    wheel_saturated = np.column_stack(
        [_series(rows, f"wheel_saturated_{i}") >= 0.5 for i in range(4)]
    )
    wheel_power = np.column_stack([_series(rows, f"wheel_power_{i}") for i in range(4)])
    wheel_temperature = np.column_stack(
        [_series(rows, f"wheel_temperature_true_{i}") for i in range(4)]
    )
    wheel_overtemperature = np.column_stack(
        [_series(rows, f"wheel_overtemperature_{i}") >= 0.5 for i in range(4)]
    )

    soc = _series(rows, "state_of_charge")
    survival_net = _series(rows, "survival_net_power_w")
    net_power = _series(rows, "net_power_w")
    projected_margin = _series(rows, "survival_time_margin_s")
    thermal_safe = _series(rows, "thermal_attitude_safe") >= 0.5
    wheel_thermal_safe = _series(rows, "wheel_thermal_safe") >= 0.5
    minimum_soc = float(cfg.safe_mode.survival_resources.minimum_survival_soc)
    soc_redline = soc <= minimum_soc
    cumulative_energy_wh = np.cumsum(net_power * dt / 3600.0)
    maximum_energy_draw_wh = float(
        max(0.0, cumulative_energy_wh[0] - np.min(cumulative_energy_wh))
    )
    initial_soc = float(cfg.safe_mode.survival_resources.initial_state_of_charge)
    usable_soc_fraction = max(initial_soc - minimum_soc, 0.0)
    minimum_capacity_wh = (
        None
        if usable_soc_fraction <= 0.0
        else maximum_energy_draw_wh / usable_soc_fraction
    )

    numeric_keys = [
        key
        for key, value in rows[0].items()
        if isinstance(value, (int, float)) and key != "t"
    ]
    nonfinite = {}
    for key in numeric_keys:
        count = int(np.count_nonzero(~np.isfinite(_series(rows, key))))
        if count:
            nonfinite[key] = count

    # Keep onboard phase decisions separate from the truth science opportunity.
    nominal_phase = _series(rows, "nominal_phase_id").astype(int)
    sequence_intervals = []
    changes = np.r_[0, np.flatnonzero(np.diff(nominal_phase)) + 1, len(rows)]
    for start, end in pairwise(changes):
        sequence_intervals.append(
            {
                "phase_id": int(nominal_phase[start]),
                "start_s": float(time[start]),
                "end_s": float(time[end - 1] + dt),
                "mode": str(rows[start]["command_mode"]),
            }
        )

    return {
        "schema_version": 4,
        "fault_scenario": fault_scenario,
        "fault_configuration": asdict(fault_parameters),
        "duration_s": float(cfg.sim.duration_s),
        "dt_s": float(cfg.sim.dt_s),
        "telemetry_rows": len(rows),
        "mission_termination": {
            "essential_power_lost": bool(np.any(_series(rows, "essential_power_lost") >= .5)),
            "loss_time_s": _first_time(time, _series(rows, "essential_power_lost") >= .5),
            "last_executed_time_s": float(time[-1]),
            "unserved_essential_energy_wh": float(_series(rows, "unserved_essential_energy_wh")[-1]),
            "semantics": "Essential-bus energy shortfall; safing/redlines are not terminal. Restart is not modeled.",
        },
        "fault_definitions": fault_definitions,
        "fault_active_intervals": fault_intervals,
        "flyby": {
            **asdict(cfg.flyby),
            "asteroid_radius_m": asteroid_radius_m,
            "closest_approach_time_s": float(time[closest_index]),
            "closest_approach_range_m": float(ranges[closest_index]),
            "closest_approach_altitude_m": float(
                ranges[closest_index] - asteroid_radius_m
            ),
            "minimum_altitude_requirement_m": float(cfg.flyby.minimum_altitude_m),
            "minimum_altitude_pass": bool(
                ranges[closest_index] - asteroid_radius_m
                >= cfg.flyby.minimum_altitude_m
            ),
        },
        "nominal_sequence": {
            "phase_intervals": sequence_intervals,
            "first_encounter_ready_time_s": _first_time(
                time, _series(rows, "encounter_ready") >= 0.5
            ),
            "payload_enabled_duration_s": float(
                np.count_nonzero(_series(rows, "science_payload_enabled") >= 0.5) * dt
            ),
            "final_state_of_charge": float(soc[-1]),
        },
        "pointing": {
            "error_scope": "measured_optical_bearing_not_truth_science_coverage",
            "coarse_to_fine_handover_time_s": _first_time(time, fine_acquired),
            "tracking_acquisition_time_s": tracking_acquisition_time,
            "fine_tracking_samples": int(np.count_nonzero(tracking)),
            "target_error_rms_deg": None
            if not len(tracking_errors)
            else float(np.sqrt(np.mean(tracking_errors**2))),
            "target_error_p95_deg": None
            if not len(tracking_errors)
            else float(np.percentile(tracking_errors, 95.0)),
            "target_error_max_deg": None
            if not len(tracking_errors)
            else float(np.max(tracking_errors)),
        },
        "science": {
            "opportunity_s": total_science_opportunity_s,
            "effective_science_s": effective_science_s,
            "retained_fraction": None
            if total_science_opportunity_s <= 0.0
            else effective_science_s / total_science_opportunity_s,
            "minimum_target_coverage": float(cfg.science.minimum_target_coverage),
            "minimum_image_snr": float(cfg.science.minimum_image_snr),
            "maximum_saturated_fraction": float(cfg.science.maximum_saturated_fraction),
            "smear_limit_pixels": float(cfg.science.smear_limit_pixels),
            "smear_violation_duration_s": float(
                np.count_nonzero(
                    science_window & (science_smear > cfg.science.smear_limit_pixels)
                )
                * dt
            ),
        },
        "reaction_wheels": {
            "maximum_momentum_fraction": float(np.max(wheel_momentum_fraction)),
            "saturation_occurred": bool(np.any(wheel_saturated)),
            "any_saturation_duration_s": float(
                np.count_nonzero(np.any(wheel_saturated, axis=1)) * dt
            ),
            "maximum_electrical_power_w": float(np.max(np.sum(wheel_power, axis=1))),
            "electrical_energy_wh": float(
                np.sum(np.sum(wheel_power, axis=1)) * dt / 3600.0
            ),
            "maximum_temperature_c": float(np.max(wheel_temperature)),
            "temperature_redline_c": float(
                cfg.wheel_electrothermal.maximum_temperature_c
            ),
            "temperature_redline_crossed": bool(np.any(wheel_overtemperature)),
            "temperature_redline_duration_s": float(
                np.count_nonzero(np.any(wheel_overtemperature, axis=1)) * dt
            ),
        },
        "health": {
            "state_of_charge": _summary(soc),
            "soc_redline": minimum_soc,
            "soc_redline_crossed": bool(np.any(soc_redline)),
            "soc_redline_duration_s": float(np.count_nonzero(soc_redline) * dt),
            "negative_survival_power_warning_duration_s": float(
                np.count_nonzero(survival_net < 0.0) * dt
            ),
            "negative_24h_margin_warning_duration_s": float(
                np.count_nonzero(projected_margin < 0.0) * dt
            ),
            "thermal_attitude_warning_duration_s": float(
                np.count_nonzero(~thermal_safe) * dt
            ),
            "normal_mode_thermal_warning_duration_s": float(
                np.count_nonzero(normal_mode & ~thermal_safe) * dt
            ),
            "wheel_temperature_redline_duration_s": float(
                np.count_nonzero(~wheel_thermal_safe) * dt
            ),
            "normal_mode_negative_survival_power_duration_s": float(
                np.count_nonzero(normal_mode & (survival_net < 0.0)) * dt
            ),
            "maximum_cumulative_energy_draw_wh": maximum_energy_draw_wh,
            "initial_usable_energy_to_redline_wh": float(
                cfg.safe_mode.survival_resources.battery_capacity_wh
                * usable_soc_fraction
            ),
            "minimum_capacity_for_this_run_without_redline_wh": minimum_capacity_wh,
        },
        "numerics": {
            "all_recorded_values_finite": not nonfinite,
            "nonfinite_counts": nonfinite,
        },
    }


def write_fault_truth(
    path: Path, history: dict[float, dict[str, bool]], faults: tuple[Fault, ...]
) -> None:
    targets = {
        fault.name: [target.full_name for target in fault.targets] for fault in faults
    }
    last: dict[str, bool] = {}
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=["time", "fault", "active", "event", "targets"]
        )
        writer.writeheader()
        for time, states in sorted(history.items()):
            for name, active in sorted(states.items()):
                previous = last.get(name, False)
                event = (
                    "start"
                    if active and not previous
                    else "end"
                    if previous and not active
                    else "active"
                    if active
                    else "inactive"
                )
                writer.writerow(
                    {
                        "time": time,
                        "fault": name,
                        "active": bool(active),
                        "event": event,
                        "targets": json.dumps(targets.get(name, [])),
                    }
                )
                last[name] = bool(active)


def fault_active_intervals(
    history: dict[float, dict[str, bool]],
) -> dict[str, list[dict[str, float | None]]]:
    intervals: dict[str, list[dict[str, float | None]]] = {}
    starts: dict[str, float] = {}
    for time, states in sorted(history.items()):
        for name, active in states.items():
            intervals.setdefault(name, [])
            if active and name not in starts:
                starts[name] = float(time)
            elif not active and name in starts:
                intervals[name].append({"start": starts.pop(name), "end": float(time)})
    for name, start in starts.items():
        intervals[name].append({"start": start, "end": None})
    return intervals


def write_scenario_manifest(
    path: Path,
    *,
    cfg: Any,
    fault_scenario: str,
    fault_parameters: Any,
    fault_definitions: list[dict[str, Any]],
    fault_intervals: dict[str, list[dict[str, float | None]]],
) -> None:
    repo_root = Path(__file__).resolve().parents[2]
    commit = subprocess.run(
        ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "-C", str(repo_root), "status", "--porcelain"],
            check=False,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    write_json(
        path,
        {
            "schema_version": 4,
            "architecture": "physical_flyby_nominal_sequence",
            "fault_scenario": fault_scenario,
            "fault_configuration": asdict(fault_parameters),
            "fault_definitions": fault_definitions,
            "fault_intervals": fault_intervals,
            "fault_provenance": provenance_manifest(),
            "configuration": asdict(cfg),
            "git_commit": commit or None,
            "git_dirty": dirty,
            "command": sys.argv,
        },
    )


def read_telemetry_rows(path: Path) -> list[dict[str, float | str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as stream:
        rows = []
        for row in csv.DictReader(stream):
            parsed: dict[str, float | str] = {}
            for key, value in row.items():
                try:
                    parsed[key] = float(value)
                except ValueError:
                    parsed[key] = value
            rows.append(parsed)
        return rows


def copy_syssim_fault_log(log_dir: Path, output_dir: Path) -> None:
    source = log_dir / "faults.csv"
    if source.exists():
        shutil.copyfile(source, output_dir / "syssim_faults.csv")


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(_jsonable(payload), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)
    return value
