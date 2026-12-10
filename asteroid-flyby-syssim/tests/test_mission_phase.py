import importlib

import numpy as np
import pytest
from asteroid_flyby_syssim.nodes.environment.ground_navigation import GroundNavigationEstimate
from asteroid_flyby_syssim.nodes.mission.mission_phase import (
    MISSION_PHASE_IDS,
    MissionPhaseConfig,
    NodeMissionContext,
    NodeMissionPhase,
    annotate_phase_rows,
    anomaly_uncertainty_deg,
    closest_approach_from_telemetry,
    phase_for_anomaly,
    phase_intervals,
    true_anomaly_from_state,
)


def test_mission_context_uses_only_delayed_ground_estimate():
    node = NodeMissionContext(mu=1.0, config=MissionPhaseConfig())
    node.i.ground_estimate.write(
        GroundNavigationEstimate(
            10.0,
            2.0,
            (1.0, 0.0, 0.0),
            (0.0, 1.0, 0.0),
            tuple(np.eye(6).reshape(-1)),
            True,
        ),
        10.0,
    )

    node.update(10.0)

    context = node.o.estimate.read().value
    assert set(node.i.__dataclass_fields__) == {"ground_estimate"}
    assert context.phase == "encounter_science"
    assert context.source_epoch_s == 2.0


def _state_at_true_anomaly(true_anomaly_deg: float, mu: float = 1.0):
    e = 2.0
    p = 1.0
    nu = np.deg2rad(true_anomaly_deg)
    r_mag = p / (1.0 + e * np.cos(nu))
    r = r_mag * np.array([np.cos(nu), np.sin(nu), 0.0])
    v = np.sqrt(mu / p) * np.array([-np.sin(nu), e + np.cos(nu), 0.0])
    return r, v


def test_phase_for_anomaly_uses_geometry_boundaries():
    cfg = MissionPhaseConfig(
        pre_encounter_start_deg=-60.0,
        science_start_deg=-5.0,
        science_end_deg=5.0,
        post_encounter_end_deg=60.0,
    )

    assert phase_for_anomaly(-60.1, cfg) == "approach"
    assert phase_for_anomaly(-60.0, cfg) == "pre_encounter"
    assert phase_for_anomaly(-5.0, cfg) == "encounter_science"
    assert phase_for_anomaly(5.0, cfg) == "post_encounter"
    assert phase_for_anomaly(60.0, cfg) == "downlink_safe"


def test_anomaly_uncertainty_matches_small_state_perturbations():
    r, v = _state_at_true_anomaly(10.)
    covariance = np.eye(6) * 1e-10
    ground = GroundNavigationEstimate(0., 0., tuple(r), tuple(v), tuple(covariance.ravel()), True)
    sigma = anomaly_uncertainty_deg(ground, 1.)
    rng = np.random.default_rng(721)
    samples = np.r_[r, v] + rng.normal(0., 1e-5, (1000, 6))
    angles = [float(true_anomaly_from_state(x[:3], x[3:], 1.)) for x in samples]
    assert sigma == pytest.approx(np.std(angles), rel=0.1)


def test_true_anomaly_and_node_outputs_match_phase_config():
    cfg = MissionPhaseConfig(science_start_deg=-5.0, science_end_deg=5.0)
    r, v = _state_at_true_anomaly(-10.0)
    node = NodeMissionPhase(mu=1.0, config=cfg)

    outputs = node.run_step(1.0, {"position": r, "velocity": v})

    assert np.isclose(true_anomaly_from_state(r, v, 1.0), -10.0)
    assert np.isclose(outputs["true_anomaly_deg"].value, -10.0)
    assert outputs["phase_id"].value == MISSION_PHASE_IDS["pre_encounter"]


def test_phase_intervals_group_annotated_rows():
    rows = [
        {"t": 0.0, "phase": "pre_encounter", "phase_id": 1, "true_anomaly_deg": -20.0},
        {"t": 1.0, "phase": "pre_encounter", "phase_id": 1, "true_anomaly_deg": -10.0},
        {"t": 2.0, "phase": "encounter_science", "phase_id": 2, "true_anomaly_deg": 0.0},
    ]

    intervals = phase_intervals(rows)

    assert [(interval.phase, interval.start_s, interval.end_s) for interval in intervals] == [
        ("pre_encounter", 0.0, 1.0),
        ("encounter_science", 2.0, 2.0),
    ]


def test_closest_approach_and_annotations_use_telemetry_range():
    rows = [
        {"t": 0.0, "rx": 3.0, "ry": 4.0, "rz": 0.0, "mission_phase_id": 1.0, "true_anomaly_deg": -20.0},
        {"t": 1.0, "rx": 1.0, "ry": 0.0, "rz": 0.0, "mission_phase_id": 2.0, "true_anomaly_deg": 0.0},
        {"t": 2.0, "rx": 2.0, "ry": 0.0, "rz": 0.0, "mission_phase_id": 4.0, "true_anomaly_deg": 80.0},
    ]
    cfg = MissionPhaseConfig()

    closest = closest_approach_from_telemetry(rows)
    assert closest is not None
    assert closest.time_s == 1.0
    assert closest.range_m == 1.0

    annotations = annotate_phase_rows(rows, cfg)
    assert [row["phase"] for row in annotations] == ["pre_encounter", "encounter_science", "downlink_safe"]


def test_mission_phase_node_is_not_exported_by_syssim():
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("syssim.nodes.mission_phase")
