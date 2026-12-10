"""Mission-phase annotation for asteroid flyby benchmark runs.

The Phase 0 neurosymbolic fault-protection benchmark needs mission context, but
the current simulator is a closest-approach flyby rather than a full asteroid
survey, sample-return, or orbital mission.  This module therefore uses a compact
closest-approach-centered abstraction: approach, pre-encounter readiness,
encounter science, post-encounter stabilization, and downlink/safe operations.
The truth phase is evaluation-only. NodeMissionContext supplies a separate
navigation-estimated phase to the nominal behavior sequencer.

Phases are keyed to osculating true anomaly instead of elapsed time.  That keeps
the annotations tied to flyby geometry: closest approach/periapsis is anomaly
zero, inbound operations are negative anomaly, and outbound operations are
positive anomaly.  This is more stable than fixed time offsets when flyby speed,
periapsis radius, or initial anomaly are changed in randomized scenarios.

This abstraction is inspired by prior small-body and flyby operations, not meant
as a universal mission taxonomy.  OSIRIS-REx documents explicit asteroid
operation phases including Approach, survey/reconnaissance, rehearsal, TAG, and
post-TAG observation; Lucy flyby reporting emphasizes closest-approach imaging
and later image return; New Horizons encounter planning centers a command
sequence around closest approach and subsequent playback; Rosetta asteroid
flyby operations discuss rehearsed flyby timelines under limited ground contact.

References:
- https://www.asteroidmission.org/asteroid-operations/
- https://science.nasa.gov/mission/lucy/
- https://www.jhuapl.edu/sites/default/files/2024-09/37-01-Bowman.pdf
- https://www.esa.int/esapub/bulletin/bulletin137/bul137i_lodiot.pdf
- https://www.isas.jaxa.jp/en/missions/spacecraft/current/hayabusa2.html
- https://science.nasa.gov/mission/near-shoemaker/
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import sqrt
from typing import Literal

import numpy as np
import torch
from syssim.core import EmptySpec, InputPort, Node, OutputPort, input_port, output_port

from ..common import as_tensor, to_float
from ..environment.ground_navigation import GroundNavigationEstimate


@dataclass(frozen=True)
class MissionContextEstimate:
    """Mission phase derived only from the delayed ground solution."""

    time: float
    phase: str
    phase_id: int
    true_anomaly_deg: float
    source_epoch_s: float
    valid: bool
    true_anomaly_std_deg: float = 0.0

MissionPhaseLabel = Literal[
    "approach",
    "pre_encounter",
    "encounter_science",
    "post_encounter",
    "downlink_safe",
]
MISSION_PHASE_LABELS: tuple[MissionPhaseLabel, ...] = (
    "approach",
    "pre_encounter",
    "encounter_science",
    "post_encounter",
    "downlink_safe",
)
MISSION_PHASE_IDS: dict[MissionPhaseLabel, int] = {
    label: idx for idx, label in enumerate(MISSION_PHASE_LABELS)
}


@dataclass
class MissionPhaseConfig:
    """True-anomaly phase boundaries for a flyby benchmark."""

    pre_encounter_start_deg: float = -45.0
    science_start_deg: float = -10.0
    science_end_deg: float = 10.0
    post_encounter_end_deg: float = 45.0

    def __post_init__(self) -> None:
        bounds = [
            self.pre_encounter_start_deg,
            self.science_start_deg,
            self.science_end_deg,
            self.post_encounter_end_deg,
        ]
        if bounds != sorted(bounds):
            raise ValueError(
                "mission phase anomaly boundaries must be monotonically increasing"
            )
        if self.science_start_deg > 0.0 or self.science_end_deg < 0.0:
            raise ValueError("encounter science must bracket zero true anomaly")


@dataclass(frozen=True)
class ClosestApproach:
    """Closest-approach event inferred from simulated telemetry."""

    time_s: float
    range_m: float


@dataclass(frozen=True)
class MissionPhaseInterval:
    """One clipped phase interval in simulation time."""

    phase: MissionPhaseLabel
    phase_id: int
    start_s: float
    end_s: float
    start_true_anomaly_deg: float
    end_true_anomaly_deg: float


@dataclass
class NodeMissionPhaseInputs:
    """Input ports for mission-phase annotation."""

    position: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    velocity: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))


@dataclass
class NodeMissionPhaseOutputs:
    """Output ports for mission-phase annotation."""

    phase_id: OutputPort[int] = output_port(int)
    true_anomaly_deg: OutputPort[float] = output_port(float)


class NodeMissionPhase(
    Node[NodeMissionPhaseInputs, NodeMissionPhaseOutputs, EmptySpec, MissionPhaseConfig]
):
    """Annotate each flyby step with anomaly-based mission phase context."""

    Inputs = NodeMissionPhaseInputs
    Outputs = NodeMissionPhaseOutputs
    Config = MissionPhaseConfig

    def __init__(self, mu: float, config: MissionPhaseConfig | None = None, **kwargs):
        self._mu = float(mu)
        super().__init__(config=config, **kwargs)
        self._i = self.i
        self._o = self.o

    def update(self, sim_time: float) -> None:
        position = self.i.position.read().value
        velocity = self.i.velocity.read().value
        if position is None or velocity is None:
            return
        anomaly_deg = true_anomaly_from_state(position, velocity, self._mu)
        phase = phase_for_anomaly(to_float(anomaly_deg), self.config)
        self.o.true_anomaly_deg.write(anomaly_deg, sim_time)
        self.o.phase_id.write(MISSION_PHASE_IDS[phase], sim_time)


@dataclass
class NodeMissionContextInputs:
    ground_estimate: InputPort[GroundNavigationEstimate] = input_port(
        GroundNavigationEstimate
    )


@dataclass
class NodeMissionContextOutputs:
    estimate: OutputPort[MissionContextEstimate] = output_port(MissionContextEstimate)


class NodeMissionContext(
    Node[
        NodeMissionContextInputs,
        NodeMissionContextOutputs,
        EmptySpec,
        MissionPhaseConfig,
    ]
):
    """Derive onboard phase context exclusively from the delayed ground state."""

    Inputs = NodeMissionContextInputs
    Outputs = NodeMissionContextOutputs
    Config = MissionPhaseConfig

    def __init__(self, mu: float, config: MissionPhaseConfig | None = None, **kwargs):
        self._mu = float(mu)
        super().__init__(config=config, **kwargs)

    def update(self, sim_time: float) -> None:
        ground = self.i.ground_estimate.read().value
        if ground is None or not ground.valid:
            self.o.estimate.write(
                MissionContextEstimate(
                    float(sim_time), "unknown", -1, float("nan"), float("nan"), False
                ),
                sim_time,
            )
            return
        anomaly = to_float(
            true_anomaly_from_state(ground.position_m, ground.velocity_mps, self._mu)
        )
        phase = phase_for_anomaly(anomaly, self.config)
        self.o.estimate.write(
            MissionContextEstimate(
                time=float(sim_time),
                phase=phase,
                phase_id=MISSION_PHASE_IDS[phase],
                true_anomaly_deg=anomaly,
                source_epoch_s=float(ground.epoch_s),
                valid=True,
                true_anomaly_std_deg=anomaly_uncertainty_deg(ground, self._mu),
            ),
            sim_time,
        )


def anomaly_uncertainty_deg(ground: GroundNavigationEstimate, mu: float) -> float:
    """First-order anomaly uncertainty from the onboard six-state covariance.

    Central differences are batched for speed; angle differences are wrapped.
    This uses the delivered covariance, including its propagation assumptions.
    """
    state = np.r_[ground.position_m, ground.velocity_mps]
    steps = np.maximum(np.abs(state) * 1e-5, 1e-5)
    offsets = np.diag(steps)
    states = np.r_[state + offsets, state - offsets]
    r, v = states[:, :3], states[:, 3:]
    h = np.cross(r, v)
    eccentricity = np.cross(v, h) / mu - r / np.linalg.norm(r, axis=1)[:, None]
    e_norm = np.linalg.norm(eccentricity, axis=1)
    h_norm = np.linalg.norm(h, axis=1)
    if np.any(e_norm < 1e-9) or np.any(h_norm < 1e-12):
        return 180.0  # Anomaly is ill-conditioned for a circular/degenerate state.
    e_hat = eccentricity / e_norm[:, None]
    p_hat = np.cross(h / h_norm[:, None], e_hat)
    angles = np.arctan2(np.sum(r * p_hat, axis=1), np.sum(r * e_hat, axis=1))
    difference = (angles[:6] - angles[6:] + np.pi) % (2 * np.pi) - np.pi
    gradient = difference / (2 * steps)
    variance = gradient @ np.asarray(ground.covariance).reshape(6, 6) @ gradient
    return float(np.rad2deg(np.sqrt(max(variance, 0.0))))


def mission_phase_label(phase_id: int) -> MissionPhaseLabel:
    """Return the label for a numeric mission-phase id."""
    return MISSION_PHASE_LABELS[int(phase_id)]


def phase_for_anomaly(
    true_anomaly_deg: float, config: MissionPhaseConfig
) -> MissionPhaseLabel:
    """Return the mission phase label for a signed true anomaly."""
    if true_anomaly_deg < config.pre_encounter_start_deg:
        return "approach"
    if true_anomaly_deg < config.science_start_deg:
        return "pre_encounter"
    if true_anomaly_deg < config.science_end_deg:
        return "encounter_science"
    if true_anomaly_deg < config.post_encounter_end_deg:
        return "post_encounter"
    return "downlink_safe"


def true_anomaly_from_state(position, velocity, mu: float) -> torch.Tensor:
    """Compute signed osculating true anomaly from two-body state vectors."""
    r = as_tensor(position)
    v = as_tensor(velocity)
    r_norm = torch.linalg.norm(r)
    h_vec = torch.linalg.cross(r, v)
    h_norm = torch.linalg.norm(h_vec)
    if to_float(r_norm) < 1e-12 or to_float(h_norm) < 1e-12:
        return as_tensor(0.0)

    e_vec = torch.linalg.cross(v, h_vec) / float(mu) - r / r_norm
    e_norm = torch.linalg.norm(e_vec)
    if to_float(e_norm) < 1e-12:
        return torch.rad2deg(torch.atan2(r[1], r[0]))
    e_hat = e_vec / e_norm
    p_hat = torch.linalg.cross(h_vec / h_norm, e_hat)
    return torch.rad2deg(torch.atan2(torch.dot(r, p_hat), torch.dot(r, e_hat)))


def phase_intervals(
    rows: Iterable[dict[str, float | str]],
) -> list[MissionPhaseInterval]:
    """Return contiguous mission-phase intervals from phase-annotated rows."""
    sorted_rows = sorted(rows, key=lambda row: float(row["t"]))
    intervals: list[MissionPhaseInterval] = []
    start_row: dict[str, float | str] | None = None
    prev_row: dict[str, float | str] | None = None
    for row in sorted_rows:
        if start_row is None:
            start_row = row
            prev_row = row
            continue
        assert prev_row is not None
        if row["phase"] != prev_row["phase"]:
            intervals.append(_interval_from_rows(start_row, prev_row))
            start_row = row
        prev_row = row
    if start_row is not None and prev_row is not None:
        intervals.append(_interval_from_rows(start_row, prev_row))
    return intervals


def _interval_from_rows(
    start_row: dict[str, float | str], end_row: dict[str, float | str]
) -> MissionPhaseInterval:
    phase = start_row["phase"]
    phase_id = int(start_row.get("phase_id", MISSION_PHASE_IDS[phase]))  # type: ignore[index]
    return MissionPhaseInterval(
        phase=phase,  # type: ignore[arg-type]
        phase_id=phase_id,
        start_s=float(start_row["t"]),
        end_s=float(end_row["t"]),
        start_true_anomaly_deg=float(start_row["true_anomaly_deg"]),
        end_true_anomaly_deg=float(end_row["true_anomaly_deg"]),
    )


def annotate_phase_rows(
    rows: Iterable[dict[str, float]], config: MissionPhaseConfig
) -> list[dict[str, float | str]]:
    """Return one mission-phase row per telemetry row."""
    annotated: list[dict[str, float | str]] = []
    for row in rows:
        anomaly_deg = float(row["true_anomaly_deg"])
        if "mission_phase_id" in row:
            phase_id = int(row["mission_phase_id"])
            phase = mission_phase_label(phase_id)
        else:
            phase = phase_for_anomaly(anomaly_deg, config)
            phase_id = MISSION_PHASE_IDS[phase]
        annotated.append(
            {
                "t": row["t"],
                "phase": phase,
                "phase_id": phase_id,
                "true_anomaly_deg": anomaly_deg,
            }
        )
    return annotated


def closest_approach_from_telemetry(
    rows: Iterable[dict[str, float]],
) -> ClosestApproach | None:
    """Infer closest approach from telemetry rows containing ``t`` and ``r*``."""
    best: ClosestApproach | None = None
    for row in rows:
        range_m = sqrt(row["rx"] ** 2 + row["ry"] ** 2 + row["rz"] ** 2)
        if best is None or range_m < best.range_m:
            best = ClosestApproach(time_s=row["t"], range_m=range_m)
    return best
