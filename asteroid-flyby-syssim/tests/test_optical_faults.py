"""Detector faults reach the measured frame and preserve reset semantics."""

from dataclasses import dataclass

import numpy as np
import pytest
from syssim.core import EmptySpec, FaultContext, Node, NodeSystem, OutputPort, output_port

from asteroid_flyby_syssim.faults.optical import DetectorFailedRegionFault
from asteroid_flyby_syssim.faults.camera import CameraHotPixelsFault, CameraIntermittentReadoutGapFault
from asteroid_flyby_syssim.nodes.imaging.camera import CameraConfig, NodeAsteroidCamera
from test_mitsuba_camera import sphere


@dataclass
class PhaseOutputs:
    """Physical anomaly used only by the fault injection schedule."""
    true_anomaly_deg: OutputPort[float] = output_port(float)


class Phase(Node[EmptySpec, PhaseOutputs, EmptySpec, EmptySpec]):
    """Minimal phase source for a bounded detector-fault test."""
    Outputs = PhaseOutputs

    def update(self, sim_time):
        """Leave the externally supplied anomaly unchanged."""


@pytest.fixture
def system(monkeypatch):
    """Construct a camera with analytic test geometry, without a flyby."""
    cfg = CameraConfig(width=64, height=48, fov_deg=2., exposure_s=.02,
                       starfield=False, solar_band_irradiance_w_m2=.1, spp=16)
    asset = sphere(cfg).asset
    monkeypatch.setattr('asteroid_flyby_syssim.nodes.imaging.assets.load_shape', lambda *a, **k: asset)
    result = NodeSystem(strict_types=True)
    result.add_node(Phase(name='mission_phase'))
    result.add_node(NodeAsteroidCamera(config=cfg, name='optical_camera'))
    result.initialize(dt=.5)
    return result


def apply_at(system, fault, anomaly, time):
    """Evaluate and apply the real scheduled fault at a physical anomaly."""
    system.get_node('mission_phase').o.true_anomaly_deg.write(anomaly, time)
    context = FaultContext(system, fault, time, fault.targets)
    active = fault.evaluate(context)
    if active:
        fault.mutate(context)
    return active


def acquire(system):
    """Acquire a lit target using the camera's measured output port."""
    camera = system.get_node('optical_camera')
    inputs = dict(position=np.array([-100000., 0., 0.]), q=np.array([1., 0., 0., 0.]),
                  velocity=np.zeros(3), w=np.zeros(3), sun_direction_i=np.array([-1., 0., 0.]))
    for key, value in inputs.items():
        getattr(camera.i, key).write(value, 2.)
    camera.update(2.)
    return camera.o.frame.read().value


def test_anomaly_onset_latches_and_reset_restores_photoresponse(system):
    """A persistent detector fault uses anomaly onset and resets nominally."""
    fault = DetectorFailedRegionFault(system, region_pixels=(25, 0, 29, 48))
    system.add_faults(fault)
    fault.initialize()
    assert not apply_at(system, fault, -16., 10000.)
    assert apply_at(system, fault, -15., 10000.5)
    assert apply_at(system, fault, -16., 10001.)
    assert fault.targets[0].value == (25, 0, 29, 48)
    system.initialize(dt=.5)
    assert fault.targets[0].value is None and not fault.triggered


def test_failed_region_changes_photons_and_retains_read_noise(system):
    """Plant photoresponse loss changes measurements and geometric usability."""
    healthy = acquire(system)
    camera = system.get_node('optical_camera')
    nominal_coverage = camera.o.truth.read().value.coverage
    fault = DetectorFailedRegionFault(system, region_pixels=(28, 0, 36, 48))
    fault.initialize()
    assert apply_at(system, fault, -15., 2.)
    failed = acquire(system)
    assert failed.image_e[16:32, 28:36].mean() < healthy.image_e[16:32, 28:36].mean()/10
    assert failed.image_e[:, 28:36].std() > 0.
    assert camera.o.truth.read().value.coverage < nominal_coverage


@pytest.mark.parametrize('kind', [CameraHotPixelsFault, CameraIntermittentReadoutGapFault])
def test_readout_faults_transform_frame_packets_in_electron_units(system, kind):
    """Array fault adapters target OpNav's frame, not a visualization port."""
    frame = acquire(system)
    fault = kind(system, start_time_s=0.)
    target, = fault.targets
    assert target.full_name == 'optical_camera.frame'
    result = fault.transform(frame, context=FaultContext(system, fault, 2., fault.targets), target=target)
    assert result.time_s == frame.time_s and not result.image_e.flags.writeable
    if kind is CameraHotPixelsFault:
        assert np.all(result.image_e[:8, :8] == target.node.config.full_well_e)
    else:
        assert np.all(result.image_e == 0.)


def test_invalid_defect_bounds_and_missing_anomaly(system):
    """Rectangular detector bounds and unavailable anomaly cannot be bypassed."""
    with pytest.raises(ValueError):
        DetectorFailedRegionFault(system, region_pixels=(0, 0, 20, 64))
    fault = DetectorFailedRegionFault(system, region_pixels=(0, 0, 20, 48))
    fault.initialize()
    assert not fault.evaluate(FaultContext(system, fault, 1e8, fault.targets))
    assert not apply_at(system, fault, np.nan, 1e8)
