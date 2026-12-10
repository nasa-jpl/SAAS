"""Provenance and scope limits for the active baseline fault set."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class FaultProvenance:
    """Connect an injected mechanism to its research source and modeling limits."""
    source_key: str
    family: str
    component: str
    modes: tuple[str, ...]
    citation: str
    source_url: str
    simulator_scope: str


FAULT_PROVENANCE = {
    "detector_dark_current": FaultProvenance(
        source_key="becker_jpl_08_22",
        family="dark_current",
        component="camera_detector",
        modes=("localized_high_dark_current",),
        citation="Becker et al., JPL 08-22 (2008), detector radiation testing",
        source_url="https://nepp.nasa.gov/files/16411/08_164_3_JPL_Becker.pdf",
        simulator_scope="A fixed excess-electron-rate patch before shot/read noise; not a reconstructed flight failure.",
    ),
    "detector_photosensitivity": FaultProvenance(
        source_key="rao_wang_theuwissen_2007",
        family="photosensitivity",
        component="camera_detector",
        modes=("localized_photosensitivity_loss",),
        citation="Rao, Wang and Theuwissen, ESSDERC (2007), radiation-induced sensitivity degradation",
        source_url="https://www.harvestimaging.com/pubdocs/115_2007_sep_ESSDERC_gamma_degradation.pdf",
        simulator_scope="A fixed incident-photon response patch with ordinary dark/read noise; no radiation transport model.",
    ),
    "reaction_wheel": FaultProvenance(
        source_key="kumar_rw_loe_2018",
        family="reaction_wheel",
        component="reaction_wheel",
        modes=("loss_of_effectiveness", "friction_or_stall", "intermittent_torque"),
        citation="Kumar et al., Acta Astronautica 151 (2018), 206-216",
        source_url="https://doi.org/10.1016/j.actaastro.2018.05.004",
        simulator_scope="Controlled torque-authority, friction, and temporal actuator faults.",
    ),
    "wheel_encoder": FaultProvenance(
        source_key="wheel_encoder_measurement_model",
        family="reaction_wheel_encoder",
        component="wheel_speed_encoder",
        modes=("additive_bias", "intermittent_additive_bias", "irregular_burst_bias"),
        citation="Controlled measurement-fault hypothesis; no occurrence-rate claim.",
        source_url="",
        simulator_scope=(
            "Additive bias on encoder feedback used by control and diagnosis; "
            "physical wheel state is unchanged."
        ),
    ),
    "encoder_burst_timing": FaultProvenance(
        source_key="zhao_intermittent_2020",
        family="reaction_wheel_encoder",
        component="wheel_speed_encoder",
        modes=("irregular_burst_bias",),
        citation="Zhao et al., Journal of Process Control 92 (2020), 296-309",
        source_url="https://doi.org/10.1016/j.jprocont.2020.07.002",
        simulator_scope="Generic intermittent-fault detectability motivation, not encoder-specific rates.",
    ),
    "wheel_dwell_friction": FaultProvenance(
        source_key="cassini_low_speed_drag_2004",
        family="reaction_wheel",
        component="reaction_wheel",
        modes=("low_speed_dwell_friction",),
        citation="NASA/JPL Lesson 1416: Cassini RWA Flight Anomaly Due to Extended Use at Slow Speed (2004)",
        source_url="https://llis.nasa.gov/lesson/1416",
        simulator_scope=(
            "Reversible drag state in an already degraded bearing; speed bands, "
            "time constants and severity are illustrative, not life-test calibration."
        ),
    ),
}


def provenance_manifest() -> list[dict[str, object]]:
    """Export source records in stable order for simulation metadata."""
    return [asdict(FAULT_PROVENANCE[key]) for key in sorted(FAULT_PROVENANCE)]
