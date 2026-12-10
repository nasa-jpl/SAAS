"""Persistent detector photoresponse loss with a flyby-anomaly onset.

This fault changes plant response before detector noise. It never provides a
fault mask or a synthetic bearing to navigation. Region sizes are assumptions.
"""

from math import isfinite
from numbers import Integral

from syssim.fault import FaultMetadata, StuckValueFault, resolve_fault_targets

from .scenarios import TrueAnomalyOnsetFault


def _onset(value):
    """Validate the physical anomaly at which the fault begins."""
    value = float(value)
    if not isfinite(value) or not -180. < value < 180.:
        raise ValueError('start_true_anomaly_deg must be finite and in (-180, 180)')
    return value


class DetectorFailedRegionFault(TrueAnomalyOnsetFault):
    """Persistent zero photoresponse in detector coordinates, before shot noise.

region_pixels is integer (x0, y0, x1, y1), half-open and inside the detector.
A full-height narrow region represents a shared column-group failure; an interior
rectangle assumes a shared analog photocharge-response bank. Dark/read noise are
retained; this is not a digital stuck-zero fault, a moving image-space mask, or a
single radiation-hit claim. Width and location must be recorded as assumptions.
"""

    def __init__(self, system, *, region_pixels, camera_name='optical_camera',
                 start_true_anomaly_deg=-15.):
        """Configure DetectorFailedRegionFault on the measured camera boundary."""
        onset = _onset(start_true_anomaly_deg)
        region = tuple(region_pixels)
        if len(region) != 4 or any(not isinstance(v, Integral) or isinstance(v, bool) for v in region):
            raise ValueError('region_pixels must contain four integer pixel bounds')
        region = tuple(int(v) for v in region)
        x0, y0, x1, y1 = region
        camera = system.get_node(camera_name).config
        if not (0 <= x0 < x1 <= camera.width and 0 <= y0 < y1 <= camera.image_height):
            raise ValueError('region_pixels must be nonempty and inside the detector')
        super().__init__(StuckValueFault(
            name=f'{camera_name}_failed_region', value=region,
            targets=resolve_fault_targets(system, [f'{camera_name}.dead_region']),
            metadata=FaultMetadata(
                family='detector_failed_region',
                description='Persistent detector-local loss of photoresponse; dark/read noise retained.',
                source_keys=('gallon_camera_faults_2026',),
                parameters={'camera_name': camera_name, 'region_pixels': region},
            )), onset)
