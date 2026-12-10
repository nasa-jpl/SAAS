"""Camera calibration and measurement packets independent of render backends."""

from dataclasses import dataclass, fields

import numpy as np
from scipy.spatial.transform import Rotation


def rotation_matrix(q_wxyz):
    """Convert a body-to-inertial quaternion in scalar-first convention."""
    q = np.asarray(q_wxyz, dtype=float)
    return Rotation.from_quat(q[[1, 2, 3, 0]]).as_matrix()


@dataclass
class CameraCalibration:
    """Onboard intrinsics and noise calibration, without scene information."""
    width: int = 256
    height: int | None = None
    fov_deg: float = .8
    focal_x_pixels: float | None = None
    focal_y_pixels: float | None = None
    principal_point: tuple[float, float] | None = None
    read_noise_e: float = 4.
    full_well_e: float = 30000.

    def __post_init__(self):
        """Reject invalid image dimensions and calibration constants."""
        if (type(self.width) is not int or self.width < 2
                or (self.height is not None and (type(self.height) is not int or self.height < 2))
                or not 0 < self.fov_deg < 180
                or not np.isfinite(self.read_noise_e) or self.read_noise_e < 0
                or not np.isfinite(self.full_well_e) or self.full_well_e <= 0):
            raise ValueError('Invalid camera size, field of view or detector calibration')
        if not np.all(np.isfinite([self.fx, self.fy, *self.center_pixels])) or min(self.fx, self.fy) <= 0:
            raise ValueError('Focal lengths and principal point must be finite; focal lengths positive')

    @property
    def image_height(self):
        """Use square pixels and a square film unless height is specified."""
        return self.width if self.height is None else self.height

    @property
    def fx(self):
        """Return horizontal focal length in native pixels."""
        return self.focal_x_pixels if self.focal_x_pixels is not None else self.width / (2*np.tan(np.deg2rad(self.fov_deg)/2))

    @property
    def fy(self):
        """Return vertical focal length in native pixels."""
        return self.fx if self.focal_y_pixels is None else self.focal_y_pixels

    @property
    def focal_pixels(self):
        """Return the horizontal focal length for existing scalar diagnostics."""
        return self.fx

    @property
    def center_pixels(self):
        """Return the principal point in zero-based pixel-center coordinates."""
        return self.principal_point if self.principal_point is not None else ((self.width-1)/2, (self.image_height-1)/2)

    def calibration(self):
        """Copy only fields an onboard image processor is allowed to know."""
        return CameraCalibration(**{f.name: getattr(self, f.name) for f in fields(CameraCalibration)})


@dataclass(frozen=True)
class ImageFrame:
    """Immutable measurement; time is exposure end and pixels are electrons."""
    time_s: float
    exposure_s: float
    image_e: np.ndarray
    window: tuple[int, int, int, int]
    shutter_open: bool = True

    def __deepcopy__(self, memo):
        """Share read-only published pixels when ports copy a packet."""
        return self


@dataclass(frozen=True)
class ImageTruth:
    """Evaluation-only geometry and detector statistics; never feed OpNav."""
    time_s: float
    coverage: float
    smear_pixels: float
    signal_to_noise: float
    center_pixels: tuple[float, float]
    mask: np.ndarray
    saturation_fraction: float = 0.
    photoresponsive: np.ndarray | None = None
    illuminated: np.ndarray | None = None  # Incident signal before detector-response loss.
    smear_without_jitter_pixels: float | None = None
    coverage_without_defect: float | None = None
    signal_to_noise_without_defect: float | None = None
    illuminated_failed_pixels: int | None = None
    motion_contrast_retention: float | None = None
    occupancy: np.ndarray | None = None
    depth_m: np.ndarray | None = None
    normals_i: np.ndarray | None = None
    epoch_s: float | None = None
    partially_visible: bool = False

    def __deepcopy__(self, memo):
        """Share read-only truth buffers when evaluation ports copy a packet."""
        return self
