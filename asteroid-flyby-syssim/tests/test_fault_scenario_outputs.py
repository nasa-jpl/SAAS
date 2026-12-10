import csv
import json

import pytest

from asteroid_flyby_syssim.faults.scenarios import FaultScenarioParameters
from asteroid_flyby_syssim.flyby_sim import FlybyRunConfig, run_flyby


def test_short_faulted_flyby_writes_minimal_qualification_outputs(tmp_path):
    cfg = FlybyRunConfig()
    cfg.sim.duration_s = 30.0
    cfg.sim.dt_s = 0.5
    cfg.output.output_dir = str(tmp_path)
    cfg.output.run_name = "wheel_loe_test"

    artifacts = run_flyby(
        cfg,
        fault_scenario="wheel_loss_of_effectiveness",
        fault_parameters=FaultScenarioParameters(start_true_anomaly_deg=-89.9),
    )

    for path in (
        artifacts.log_csv,
        artifacts.log_npz,
        artifacts.output_dir / "pointing.png",
        artifacts.output_dir / "health.png",
        artifacts.output_dir / "wheels.png",
        artifacts.output_dir / "fault_truth.csv",
        artifacts.output_dir / "metrics.json",
        artifacts.output_dir / "scenario_manifest.json",
        artifacts.output_dir / "syssim_faults.csv",
    ):
        assert path.exists(), path

    metrics = json.loads(
        (artifacts.output_dir / "metrics.json").read_text(encoding="utf-8")
    )
    assert metrics["duration_s"] == 30.0
    assert metrics["fault_scenario"] == "wheel_loss_of_effectiveness"
    assert "wheel_0_loss_of_effectiveness" in metrics["fault_active_intervals"]
    assert metrics["flyby"]["closest_approach_range_m"] > 0.0
    assert metrics["flyby"]["minimum_altitude_pass"] is True
    assert metrics["numerics"]["all_recorded_values_finite"] is True
    assert all(
        key in metrics
        for key in (
            "pointing",
            "science",
            "reaction_wheels",
            "health",
        )
    )
    manifest = json.loads(
        (artifacts.output_dir / "scenario_manifest.json").read_text(encoding="utf-8")
    )
    assert manifest["schema_version"] == 4
    assert manifest["architecture"] == "physical_flyby_nominal_sequence"
    assert manifest["fault_scenario"] == "wheel_loss_of_effectiveness"
    assert manifest["fault_configuration"]["start_true_anomaly_deg"] == -89.9
    assert manifest["git_commit"]
    assert isinstance(manifest["git_dirty"], bool)

    with (artifacts.output_dir / "fault_truth.csv").open(
        newline="", encoding="utf-8"
    ) as stream:
        rows = list(csv.DictReader(stream))
    starts = [row for row in rows if row["event"] == "start"]
    assert len(starts) == 1
    onset_time_s = float(starts[0]["time"])
    with artifacts.log_csv.open(newline="", encoding="utf-8") as stream:
        telemetry_by_time = {
            float(row["t"]): row for row in csv.DictReader(stream)
        }
    # Injection changes the plant; the nominal baseline applies no isolation.
    assert "diagnosis" not in metrics and "recovery" not in metrics
    assert all(float(row[f"wheel_enabled_{i}"]) == 1.0
               for row in telemetry_by_time.values() for i in range(4))
    assert all(row["command_mode"] == "sun_cruise" for row in telemetry_by_time.values())
    assert not any(key.startswith("di_") for key in next(iter(telemetry_by_time.values())))
    crossing_row = telemetry_by_time[onset_time_s - cfg.sim.dt_s]
    before_crossing_row = telemetry_by_time[onset_time_s - 2.0 * cfg.sim.dt_s]
    assert float(crossing_row["true_anomaly_deg"]) >= -89.9
    assert float(before_crossing_row["true_anomaly_deg"]) < -89.9


def test_fault_onset_outside_hyperbolic_branch_is_rejected(tmp_path):
    cfg = FlybyRunConfig()
    cfg.output.output_dir = str(tmp_path)
    with pytest.raises(ValueError, match="outside the hyperbolic anomaly branch"):
        run_flyby(
            cfg,
            fault_scenario="wheel_loss_of_effectiveness",
            fault_parameters=FaultScenarioParameters(start_true_anomaly_deg=150.0),
        )
