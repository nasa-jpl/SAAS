"""Image-based science-return and downlink metrics for flyby simulations.

These nodes intentionally do not change guidance, control, or fault behavior.
They provide evaluation telemetry for the neurosymbolic fault-protection work:
accepted camera observing time, simple ground access/link margin,
and a storage/downlink ledger.

The abstraction follows the data generation -> storage -> transmitter pattern
used in Basilisk's ``scenarioGroundDownlink``, ``dataNodeBase``, and
``spaceToGroundTransmitter`` examples, while keeping the current syssim model
small enough for fault-protection experiments.  The delayed return of New
Horizons flyby data motivates tracking stored and downlinked bits separately:
https://hanspeterschaub.info/basilisk/examples/scenarioGroundDownlink.html
https://hanspeterschaub.info/basilisk/Documentation/simulation/onboardDataHandling/spaceToGroundTransmitter/spaceToGroundTransmitter.html
https://www.nasa.gov/general/new-horizons-returns-last-bits-of-2015-flyby-data-to-earth/

The science-window scoring is inspired by small-body flyby operations where
terminal tracking protects encounter science.  The first-order smear estimate
is angular motion during exposure divided by angular resolution; NASA imaging
studies use roughly one pixel as a limiting smear criterion:
https://ntrs.nasa.gov/api/citations/20220001851/downloads/AAS-22-131%20Terminal%20Tracking%20for%20the%20Lucy%20Trojan%20Asteroid%20Mission.pdf
https://ntrs.nasa.gov/api/citations/19740009051/downloads/19740009051.pdf

The simplified link equation follows the standard deep-space/smallsat link
budget framing described in NASA small spacecraft communications guidance:
https://www.nasa.gov/smallsat-institute/sst-soa/soa-communications/
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from syssim.core import EmptySpec, InputPort, Node, OutputPort, input_port, output_port

from ..common import as_tensor, normalize, quat_apply_wxyz, to_float
from .mission_phase import MISSION_PHASE_IDS
from ..imaging.measurement import ImageTruth

SCIENCE_METRIC_VERSION = 'motion_contrast_time_v1'


def _clip01(value) -> torch.Tensor:
    return torch.clamp(as_tensor(value), 0.0, 1.0)


def _angle_deg(a, b) -> torch.Tensor:
    a_hat = normalize(a)
    b_hat = normalize(b)
    denom_ok = (torch.linalg.norm(a_hat) > 1e-12) & (torch.linalg.norm(b_hat) > 1e-12)
    cos_angle = torch.clamp(torch.dot(a_hat, b_hat), -1.0, 1.0)
    angle = torch.rad2deg(torch.acos(cos_angle))
    return torch.where(denom_ok, angle, as_tensor(180.0))


@dataclass
class ScienceReturnConfig:
    """Eligibility for motion-contrast-weighted camera observing time.

    Coverage, exposure-integrated smear, SNR and saturation come from the actual
    image-generating plant. The primary metric replaces binary blur acceptance
    with motion contrast squared, normalized to the static instrument; the old
    accepted-slot count remains secondary. Legacy motion-contrast attribution is unavailable for the Mitsuba camera;
    only geometric eligibility and measured detector statistics are retained. Neither score is science bits
    or a navigation-validity guarantee. Above-threshold SNR is not graded.
    """

    smear_limit_pixels: float = 1.0
    """Maximum image motion during an exposure [pixels]."""
    minimum_image_snr: float = 50.0
    minimum_target_coverage: float = 0.90
    maximum_saturated_fraction: float = 0.02


@dataclass
class NodeScienceReturnOutputs:
    """Science-return quantities produced at each simulation step."""

    science_opportunity_s: OutputPort[float] = output_port(float)
    effective_science_s: OutputPort[float] = output_port(float)
    accepted_science_s: OutputPort[float] = output_port(float)
    science_quality: OutputPort[float] = output_port(float)
    pointing_error_deg: OutputPort[float] = output_port(float)
    smear_pixels: OutputPort[float] = output_port(float)
    pointing_requirement_met: OutputPort[bool] = output_port(bool)
    smear_requirement_met: OutputPort[bool] = output_port(bool)
    payload_enabled: OutputPort[bool] = output_port(bool)


@dataclass
class OpticalScienceInputs:
    truth: InputPort[ImageTruth] = input_port(ImageTruth)
    phase_id: InputPort[int] = input_port(int)
    payload_enabled: InputPort[bool] = input_port(bool)
    safe_requested: InputPort[bool] = input_port(bool)
    essential_power_lost: InputPort[bool] = input_port(bool)


class NodeOpticalScience(Node[OpticalScienceInputs, NodeScienceReturnOutputs, EmptySpec, ScienceReturnConfig]):
    """Contrast-weighted slots, counted once; no reward for extra short frames.

    Each eligible slot contributes duration times its exposure-motion contrast
    retention. Absolute output is weighted observing seconds, not information
    bits. Keep binary accepted time separately for comparison with the old score.
    This is a disclosed post-hoc metric revision, requiring fresh matched tests.
    Exposure affects SNR/blur but cannot multiply the number of camera slots.
    """
    Inputs, Outputs, Config = OpticalScienceInputs, NodeScienceReturnOutputs, ScienceReturnConfig

    def __init__(self, sample_period_s=2., config=None, **kwargs):
        super().__init__(config=config or ScienceReturnConfig(), **kwargs)
        self.sample_period_s = sample_period_s

    def initialize(self):
        self.last_time = None
        self.last_frame_time = -np.inf
        self.pending_opportunity = 0.
        self.last_quality = 0.

    def update(self, sim_time):
        dt = 0. if self.last_time is None else max(0., sim_time-self.last_time)
        self.last_time = sim_time
        phase = self.i.phase_id.read().value
        science = phase is not None and int(phase) == MISSION_PHASE_IDS['encounter_science']
        opportunity = dt if science else 0.
        self.pending_opportunity = min(self.sample_period_s, self.pending_opportunity+opportunity) if science else 0.
        truth = self.i.truth.read().value
        payload = self.i.payload_enabled.read().value
        safe = self.i.safe_requested.read().value
        lost = bool(self.i.essential_power_lost.read().value)
        enabled = payload is not None and bool(payload) and not bool(safe) and not lost
        if lost:
            self.pending_opportunity = 0.
        quality = effective = accepted = 0.
        coverage_ok = blur_ok = False
        smear = 0. if truth is None else truth.smear_pixels
        if truth is not None and truth.time_s > self.last_frame_time:
            self.last_frame_time = truth.time_s
            coverage_ok = truth.coverage >= self.config.minimum_target_coverage
            blur_ok = smear <= self.config.smear_limit_pixels
            eligible = (enabled and coverage_ok
                        and truth.signal_to_noise >= self.config.minimum_image_snr
                        and truth.saturation_fraction <= self.config.maximum_saturated_fraction)
            retention = truth.motion_contrast_retention
            # Missing trajectory-derived quality is unavailable, never perfect.
            if retention is not None and np.isfinite(retention) and 0 <= retention <= 1:
                quality = float(eligible)*retention
            accepted = self.pending_opportunity*float(eligible and blur_ok) if science else 0.
            effective = self.pending_opportunity*quality if science else 0.
            self.last_quality = quality
            self.pending_opportunity = 0.
        self.o.science_opportunity_s.write(opportunity, sim_time)
        self.o.effective_science_s.write(effective, sim_time)
        self.o.accepted_science_s.write(accepted, sim_time)
        fresh = 0 <= sim_time-self.last_frame_time <= 1.5*self.sample_period_s
        self.o.science_quality.write(self.last_quality if science and enabled and fresh else 0., sim_time)
        self.o.pointing_error_deg.write(0., sim_time)  # Coverage replaces centering.
        self.o.smear_pixels.write(smear, sim_time)
        self.o.pointing_requirement_met.write(coverage_ok, sim_time)
        self.o.smear_requirement_met.write(blur_ok, sim_time)
        self.o.payload_enabled.write(enabled, sim_time)


@dataclass
class CommunicationConfig:
    """Simple DSN-like ground contact and link-budget model."""

    ground_station_lat_deg: float = 35.2472
    """Representative DSN Goldstone latitude [deg]."""
    ground_station_lon_deg: float = -116.7933
    """Representative DSN Goldstone longitude [deg]."""
    min_elevation_deg: float = 10.0
    """Minimum ground-station elevation for a contact [deg]."""
    spacecraft_ra_deg: float = 40.0
    """Fixed apparent spacecraft right ascension in the Earth frame [deg]."""
    spacecraft_dec_deg: float = 15.0
    """Fixed apparent spacecraft declination in the Earth frame [deg]."""
    earth_direction_i: tuple[float, float, float] = (0.4, -0.8, 0.45)
    """Fixed spacecraft-to-Earth direction in the asteroid inertial frame."""
    hga_boresight_body: tuple[float, float, float] = (-1.0, 0.0, 0.0)
    """High-gain antenna boresight in body coordinates."""
    earth_range_m: float = 2.0 * 149_597_870_700.0
    """Nominal Earth-spacecraft range [m]."""
    frequency_hz: float = 8.4e9
    """X-band downlink carrier frequency [Hz]."""
    nominal_data_rate_bps: float = 1024.0
    """Data rate used when contact and link margin are positive [bit/s]."""
    eirp_dbw: float = 42.0
    """Spacecraft effective isotropic radiated power [dBW]."""
    ground_gt_dbk: float = 54.0
    """Ground station G/T [dB/K]."""
    required_ebn0_db: float = 7.0
    """Required Eb/N0 threshold [dB]."""
    fixed_losses_db: float = 3.0
    """Atmospheric, polarization, pointing-independent, and implementation losses [dB]."""
    antenna_half_power_deg: float = 5.0
    """Approximate HGA half-power width used for pointing loss [deg]."""


@dataclass
class NodeCommunicationModelInputs:
    """Inputs for passive communication telemetry."""

    q: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(4,))
    """Body-to-inertial attitude quaternion [w, x, y, z]."""
    position: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    """Spacecraft position relative to asteroid center [m]."""


@dataclass
class NodeCommunicationModelOutputs:
    """Ground-contact and link-budget outputs."""

    contact_active: OutputPort[bool] = output_port(bool)
    elevation_deg: OutputPort[float] = output_port(float)
    hga_earth_angle_deg: OutputPort[float] = output_port(float)
    link_margin_db: OutputPort[float] = output_port(float)
    downlink_rate_bps: OutputPort[float] = output_port(float)
    contact_score: OutputPort[float] = output_port(float)
    hga_pointing_score: OutputPort[float] = output_port(float)
    link_margin_score: OutputPort[float] = output_port(float)
    downlink_rate_surrogate_bps: OutputPort[float] = output_port(float)


class NodeCommunicationModel(Node[NodeCommunicationModelInputs, NodeCommunicationModelOutputs, EmptySpec, CommunicationConfig]):
    """Compute simplified access, pointing loss, and downlink rate."""

    Inputs = NodeCommunicationModelInputs
    Outputs = NodeCommunicationModelOutputs
    Config = CommunicationConfig

    def __init__(self, config: CommunicationConfig | None = None, **kwargs):
        super().__init__(config=config, **kwargs)
        self._earth_dir_i = normalize(self.config.earth_direction_i)
        self._hga_boresight_body = normalize(self.config.hga_boresight_body)
        self._spacecraft_sky = self._spacecraft_sky_direction()
        self._station_lat_rad = np.deg2rad(self.config.ground_station_lat_deg)
        self._station_lon_rad = np.deg2rad(self.config.ground_station_lon_deg)
        self._nominal_data_rate_log10 = np.log10(max(self.config.nominal_data_rate_bps, 1.0))

    def update(self, sim_time: float):
        q = self.i.q.read().value
        position = self.i.position.read().value
        if q is None or position is None:
            self._write_unavailable(sim_time)
            return

        position = position if torch.is_tensor(position) else as_tensor(position)
        station_up = self._station_up(float(sim_time))
        elevation_deg = torch.rad2deg(torch.asin(torch.clamp(torch.dot(station_up, self._spacecraft_sky), -1.0, 1.0)))
        contact_score = torch.sigmoid((elevation_deg - self.config.min_elevation_deg) / 2.0)
        contact = to_float(elevation_deg) >= self.config.min_elevation_deg

        hga_i = quat_apply_wxyz(q, self._hga_boresight_body)
        hga_angle_deg = _angle_deg(hga_i, self._earth_dir_i)
        pointing_loss_db = 12.0 * (hga_angle_deg / max(self.config.antenna_half_power_deg, 1e-6)) ** 2
        pointing_loss_db = torch.clamp(pointing_loss_db, max=80.0)
        hga_pointing_score = torch.exp(-((hga_angle_deg / max(self.config.antenna_half_power_deg, 1e-6)) ** 2))

        c_mps = 299_792_458.0
        range_vec = self.config.earth_range_m * self._earth_dir_i - position
        range_m = torch.clamp(torch.linalg.norm(range_vec), min=1.0)
        fspl_db = 20.0 * torch.log10(4.0 * np.pi * range_m * self.config.frequency_hz / c_mps)

        # Link equation follows the common deep-space link-budget form used by
        # NASA smallsat communications guidance: C/N0 = EIRP + G/T - losses -
        # free-space path loss + 228.6 dB, then subtract data-rate bandwidth to
        # obtain Eb/N0.
        cn0_dbhz = self.config.eirp_dbw + self.config.ground_gt_dbk - fspl_db - self.config.fixed_losses_db - pointing_loss_db + 228.6
        ebn0_db = cn0_dbhz - 10.0 * self._nominal_data_rate_log10
        link_margin_db = ebn0_db - self.config.required_ebn0_db
        link_margin_score = torch.sigmoid(link_margin_db / 3.0)
        downlink_rate_bps = self.config.nominal_data_rate_bps if contact and to_float(link_margin_db) > 0.0 else 0.0
        downlink_rate_surrogate_bps = self.config.nominal_data_rate_bps * contact_score * link_margin_score

        self.o.contact_active.write(bool(contact), sim_time)
        self.o.elevation_deg.write(elevation_deg, sim_time)
        self.o.hga_earth_angle_deg.write(hga_angle_deg, sim_time)
        self.o.link_margin_db.write(link_margin_db, sim_time)
        self.o.downlink_rate_bps.write(as_tensor(downlink_rate_bps), sim_time)
        self.o.contact_score.write(contact_score, sim_time)
        self.o.hga_pointing_score.write(hga_pointing_score, sim_time)
        self.o.link_margin_score.write(link_margin_score, sim_time)
        self.o.downlink_rate_surrogate_bps.write(downlink_rate_surrogate_bps, sim_time)

    def _station_up(self, sim_time: float) -> torch.Tensor:
        theta = self._station_lon_rad + 7.2921159e-5 * sim_time
        return as_tensor([
            np.cos(self._station_lat_rad) * np.cos(theta),
            np.cos(self._station_lat_rad) * np.sin(theta),
            np.sin(self._station_lat_rad),
        ])

    def _spacecraft_sky_direction(self) -> torch.Tensor:
        ra = np.deg2rad(self.config.spacecraft_ra_deg)
        dec = np.deg2rad(self.config.spacecraft_dec_deg)
        return as_tensor([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])

    def _write_unavailable(self, sim_time: float) -> None:
        self.o.contact_active.write(False, sim_time)
        self.o.elevation_deg.write(as_tensor(-90.0), sim_time)
        self.o.hga_earth_angle_deg.write(as_tensor(180.0), sim_time)
        self.o.link_margin_db.write(as_tensor(-np.inf), sim_time)
        self.o.downlink_rate_bps.write(as_tensor(0.0), sim_time)
        self.o.contact_score.write(as_tensor(0.0), sim_time)
        self.o.hga_pointing_score.write(as_tensor(0.0), sim_time)
        self.o.link_margin_score.write(as_tensor(0.0), sim_time)
        self.o.downlink_rate_surrogate_bps.write(as_tensor(0.0), sim_time)


@dataclass
class DataStoreConfig:
    """Onboard storage ledger configuration."""

    capacity_bits: float = 64.0e9
    """Storage capacity allocated to encounter imaging [bits]."""


@dataclass
class NodeScienceDataStoreInputs:
    """Inputs for the science storage/downlink ledger."""

    raw_science_bits_generated: InputPort[float] = input_port(float)
    effective_science_bits_generated: InputPort[float] = input_port(float)
    downlink_rate_bps: InputPort[float] = input_port(float)


@dataclass
class NodeScienceDataStoreOutputs:
    """Cumulative storage and downlink outputs."""

    raw_science_bits_generated_total: OutputPort[float] = output_port(float)
    effective_science_bits_generated_total: OutputPort[float] = output_port(float)
    raw_science_bits_downlinked_total: OutputPort[float] = output_port(float)
    effective_science_bits_downlinked_total: OutputPort[float] = output_port(float)
    science_bits_stored: OutputPort[float] = output_port(float)
    science_bits_lost_storage_overflow: OutputPort[float] = output_port(float)
    storage_fill_fraction: OutputPort[float] = output_port(float)
    science_backlog_bits: OutputPort[float] = output_port(float)
    storage_overflow_pressure: OutputPort[float] = output_port(float)


class NodeScienceDataStore(Node[NodeScienceDataStoreInputs, NodeScienceDataStoreOutputs, EmptySpec, DataStoreConfig]):
    """Maintain a raw/effective science-bit storage and downlink ledger."""

    Inputs = NodeScienceDataStoreInputs
    Outputs = NodeScienceDataStoreOutputs
    Config = DataStoreConfig

    def initialize(self):
        self._last_time: float | None = None
        self._stored_raw = as_tensor(0.0)
        self._stored_effective = as_tensor(0.0)
        self._raw_generated_total = as_tensor(0.0)
        self._effective_generated_total = as_tensor(0.0)
        self._raw_downlinked_total = as_tensor(0.0)
        self._effective_downlinked_total = as_tensor(0.0)
        self._lost_overflow_total = as_tensor(0.0)

    def update(self, sim_time: float):
        raw_value = self.i.raw_science_bits_generated.read().value
        effective_value = self.i.effective_science_bits_generated.read().value
        downlink_value = self.i.downlink_rate_bps.read().value
        raw_generated = (
            raw_value
            if torch.is_tensor(raw_value)
            else as_tensor(0.0 if raw_value is None else raw_value)
        )
        effective_generated = (
            effective_value
            if torch.is_tensor(effective_value)
            else as_tensor(0.0 if effective_value is None else effective_value)
        )
        downlink_rate_bps = (
            downlink_value
            if torch.is_tensor(downlink_value)
            else as_tensor(0.0 if downlink_value is None else downlink_value)
        )
        dt = 0.0 if self._last_time is None else max(0.0, float(sim_time) - self._last_time)
        self._last_time = float(sim_time)

        self._raw_generated_total = self._raw_generated_total + raw_generated
        self._effective_generated_total = self._effective_generated_total + effective_generated

        capacity = self.config.capacity_bits
        available_capacity = torch.clamp(capacity - self._stored_raw, min=0.0)
        overflow_pressure = torch.clamp(
            (self._stored_raw + raw_generated - capacity) / max(capacity, 1.0),
            min=0.0,
        )
        stored_new_raw = torch.minimum(raw_generated, available_capacity)
        stored_new_effective = torch.where(
            raw_generated > 0.0,
            effective_generated * (stored_new_raw / torch.clamp(raw_generated, min=1e-12)),
            torch.zeros_like(effective_generated),
        )
        self._stored_raw = self._stored_raw + stored_new_raw
        self._stored_effective = self._stored_effective + stored_new_effective
        self._lost_overflow_total = self._lost_overflow_total + torch.clamp(raw_generated - stored_new_raw, min=0.0)

        downlink_raw = torch.minimum(self._stored_raw, torch.clamp(downlink_rate_bps, min=0.0) * dt)
        effective_fraction = torch.where(
            self._stored_raw > 0.0,
            self._stored_effective / torch.clamp(self._stored_raw, min=1e-12),
            torch.zeros_like(self._stored_effective),
        )
        downlink_effective = downlink_raw * effective_fraction
        self._stored_raw = self._stored_raw - downlink_raw
        self._stored_effective = torch.clamp(self._stored_effective - downlink_effective, min=0.0)
        self._raw_downlinked_total = self._raw_downlinked_total + downlink_raw
        self._effective_downlinked_total = self._effective_downlinked_total + downlink_effective

        self.o.raw_science_bits_generated_total.write(self._raw_generated_total, sim_time)
        self.o.effective_science_bits_generated_total.write(self._effective_generated_total, sim_time)
        self.o.raw_science_bits_downlinked_total.write(self._raw_downlinked_total, sim_time)
        self.o.effective_science_bits_downlinked_total.write(self._effective_downlinked_total, sim_time)
        self.o.science_bits_stored.write(self._stored_raw, sim_time)
        self.o.science_bits_lost_storage_overflow.write(self._lost_overflow_total, sim_time)
        self.o.storage_fill_fraction.write(_clip01(self._stored_raw / max(self.config.capacity_bits, 1.0)), sim_time)
        self.o.science_backlog_bits.write(self._stored_raw, sim_time)
        self.o.storage_overflow_pressure.write(overflow_pressure, sim_time)
