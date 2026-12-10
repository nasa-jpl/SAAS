"""Persistent detector damage injected through syssim parameter targets.

The spatial patches are research surrogates, not reconstructions of flight
failures. Becker et al. (2008), JPL 08-22, motivates dark-current generation:
https://nepp.nasa.gov/files/16411/08_164_3_JPL_Becker.pdf.
Rao, Wang & Theuwissen (ESSDERC 2007) motivates reduced photoresponse:
https://www.harvestimaging.com/pubdocs/115_2007_sep_ESSDERC_gamma_degradation.pdf.
"""

import numpy as np
from syssim.fault import FaultMetadata, FaultSchedule, ScheduledFault


class DetectorPatchFault(ScheduledFault):
    """Set one permanent physical detector patch without accumulating changes."""

    def __init__(self, camera, rectangle, value, *, kind, start_time_s=0.):
        """Register only the affected camera parameter and its physical units."""
        x0, y0, x1, y1 = rectangle
        cfg = camera.config
        if (kind not in ('dark_current', 'photosensitivity')
                or any(type(x) is not int for x in rectangle) or not 0 <= x0 < x1 <= cfg.width
                or not 0 <= y0 < y1 <= cfg.image_height or not np.isfinite(value)
                or value < 0 or (kind == 'photosensitivity' and value > 1)):
            raise ValueError('Invalid detector patch or physical response')
        self.rectangle, self.value, self.kind = rectangle, float(value), kind
        self.shape = (cfg.image_height, cfg.width)
        self.nominal = cfg.dark_current_e_s if kind == 'dark_current' else 1.
        target = camera.p.dark_current_map_e_s if kind == 'dark_current' else camera.p.photosensitivity_map
        source = 'becker_jpl_08_22' if kind == 'dark_current' else 'rao_wang_theuwissen_2007'
        super().__init__(name=kind, targets=[target], schedule=FaultSchedule(start_time_s=start_time_s),
                         metadata=FaultMetadata(family=kind, source_keys=(source,),
                                                parameters={'rectangle': rectangle, 'value': value}))

    def mutate(self, context):
        """Rebuild a nominal map with the same patch on every active evaluation."""
        result = np.full(self.shape, self.nominal)
        x0, y0, x1, y1 = self.rectangle
        result[y0:y1, x0:x1] = self.nominal+self.value if self.kind == 'dark_current' else self.value
        context.write(context.targets[0], result)


class CameraDarkCurrentFault(DetectorPatchFault):
    """Add an excess dark-electron rate before photon and read noise."""

    def __init__(self, camera, rectangle, excess_e_s, *, start_time_s=0.):
        """Choose a fixed damaged patch and its excess electrons per second."""
        super().__init__(camera, rectangle, excess_e_s, kind='dark_current', start_time_s=start_time_s)


class CameraPhotosensitivityFault(DetectorPatchFault):
    """Attenuate photon collection while preserving normal dark/read noise."""

    def __init__(self, camera, rectangle, response, *, start_time_s=0.):
        """Choose the surviving photon response fraction inside the patch."""
        super().__init__(camera, rectangle, response, kind='photosensitivity', start_time_s=start_time_s)
