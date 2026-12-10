import numpy as np

from asteroid_flyby_syssim.nodes.mission.science import CommunicationConfig, DataStoreConfig, NodeCommunicationModel, NodeScienceDataStore, NodeOpticalScience, ScienceReturnConfig
from asteroid_flyby_syssim.nodes.mission.mission_phase import MISSION_PHASE_IDS
from asteroid_flyby_syssim.nodes.imaging.measurement import ImageTruth


def score_image(*, coverage=1., smear=0., snr=100., saturation=0., safe=False, retention=1.):
    """Controlled image-plant outputs test requirement boundaries, not DI facts."""
    node = NodeOpticalScience(config=ScienceReturnConfig(), name="science_return")
    node.initialize()
    node.i.phase_id.write(MISSION_PHASE_IDS["encounter_science"], 0.)
    node.i.payload_enabled.write(True, 0.)
    node.i.safe_requested.write(safe, 0.)
    node.update(0.)
    node.i.truth.write(ImageTruth(2., coverage, smear, snr, (127.5, 127.5),
                                 np.ones((256, 256), bool), saturation,
                                 motion_contrast_retention=retention), 2.)
    node.update(2.)
    return node


def test_actual_camera_slot_generates_science_once_without_exposure_count_reward():
    node = score_image()
    assert node.o.science_opportunity_s.read().value == 2.
    assert node.o.effective_science_s.read().value == 2.
    assert node.o.science_quality.read().value == 1.
    node.update(2.5)  # Cached frame cannot create a second reward.
    assert node.o.effective_science_s.read().value == 0.


def test_optical_requirements_and_safe_mode_remove_science_but_not_opportunity():
    for options in ({'coverage': .89}, {'snr': 49.},
                    {'saturation': .03}, {'safe': True}):
        node = score_image(**options)
        assert node.o.science_opportunity_s.read().value == 2.
        assert node.o.effective_science_s.read().value == 0.
    assert not {'pointing_requirement_deg', 'exposure_s', 'angular_resolution_deg_per_pixel'} & set(
        ScienceReturnConfig.__dataclass_fields__)


def test_continuous_motion_quality_replaces_only_primary_smear_cutoff():
    node = score_image(smear=1.01, retention=.6)
    assert node.o.effective_science_s.read().value == 1.2
    assert node.o.accepted_science_s.read().value == 0.
    assert not node.o.smear_requirement_met.read().value
    node = score_image(smear=.99, retention=.6)
    assert node.o.effective_science_s.read().value == 1.2
    assert node.o.accepted_science_s.read().value == 2.


def test_missing_or_invalid_motion_quality_is_not_perfect_science():
    for retention in (None, np.nan, -1., 1.01):
        node = score_image(retention=retention)
        assert node.o.effective_science_s.read().value == 0.
        assert node.o.accepted_science_s.read().value == 2.


def test_communication_model_reports_contact_and_positive_downlink_rate():
    node = NodeCommunicationModel(
        config=CommunicationConfig(
            ground_station_lat_deg=0.0,
            ground_station_lon_deg=0.0,
            spacecraft_ra_deg=0.0,
            spacecraft_dec_deg=0.0,
            earth_direction_i=(-1.0, 0.0, 0.0),
            hga_boresight_body=(-1.0, 0.0, 0.0),
        ),
        name="communication",
    )
    node.i.q.write(np.array([1.0, 0.0, 0.0, 0.0]), 0.0)
    node.i.position.write(np.zeros(3), 0.0)
    node.update(0.0)

    assert node.o.contact_active.read().value is True
    assert node.o.elevation_deg.read().value > 80.0
    assert node.o.hga_earth_angle_deg.read().value == 0.0
    assert node.o.link_margin_db.read().value > 0.0
    assert node.o.downlink_rate_bps.read().value > 0.0


def test_science_data_store_accumulates_downlink_and_overflow():
    node = NodeScienceDataStore(config=DataStoreConfig(capacity_bits=100.0), name="science_data_store")
    node.initialize()
    node.i.raw_science_bits_generated.write(80.0, 0.0)
    node.i.effective_science_bits_generated.write(40.0, 0.0)
    node.i.downlink_rate_bps.write(0.0, 0.0)
    node.update(0.0)
    node.i.raw_science_bits_generated.write(50.0, 10.0)
    node.i.effective_science_bits_generated.write(25.0, 10.0)
    node.i.downlink_rate_bps.write(5.0, 10.0)
    node.update(10.0)

    assert node.o.raw_science_bits_generated_total.read().value == 130.0
    assert node.o.science_bits_lost_storage_overflow.read().value == 30.0
    assert node.o.raw_science_bits_downlinked_total.read().value == 50.0
    assert node.o.science_bits_stored.read().value == 50.0
