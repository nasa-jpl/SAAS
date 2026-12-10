"""Classical centroid navigation and image-driven fine attitude guidance.

Image processing, bearing filtering and pointing remain separate from learned
DI. The spherical Lambert photocentre correction is an analytical approximation
to an unknown irregular body, not a fit to plant shapes. Buonagura et al. (2022)
Sec. 2.1 discusses this limitation: https://doi.org/10.1007/s40295-022-00348-6.
All node inputs are sensor packets, commanded settings or onboard ephemerides.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import label, median_filter
from scipy.spatial.transform import Rotation
from syssim.core import EmptySpec, InputPort, Node, OutputPort, input_port, output_port

from ..common import to_numpy
from ..attitude.guidance import NodeTrackingGuidanceOutputs
from .measurement import ImageFrame, CameraCalibration, rotation_matrix


def unit(v):
    """Normalize an observed vector without amplifying a zero norm."""
    return np.asarray(v)/max(float(np.linalg.norm(v)), 1e-12)


def lambert_centroid_fraction(phase_rad):
    """Photocentre shift/radius toward projected Sun for a Lambert sphere."""
    a = np.clip(phase_rad, 0., np.pi-1e-5)
    return (3*np.pi/16 * np.sin(a)*(1+np.cos(a))
            / max(np.sin(a)+(np.pi-a)*np.cos(a), 1e-12))


@dataclass(frozen=True)
class OpticalEstimate:
    """Measured bearing and uncertainty at the exposure midpoint."""
    time_s: float
    valid: bool
    bearing_i: tuple[float, float, float]
    covariance_rad2: tuple[float, float]
    centroid_pixels: tuple[float, float]
    radius_pixels: float
    brightness_e: float
    snr: float
    saturation: float
    sharpness: float
    innovation_rad: float
    reason: str = ''
    epoch_s: float = 0.  # Bearing's exposure midpoint; time_s remains receipt/end.

    def __deepcopy__(self, memo):
        """Share this immutable estimate between ports."""
        return self


@dataclass
class OpNavConfig:
    """Thresholds and shape-mismatch allowance for classical centroid OpNav."""
    signal_threshold_sigma: float = 5.0
    minimum_blob_pixels: int = 4
    minimum_snr: float = 5.0
    shape_error_fraction: float = 0.12
    maximum_age_s: float = 6.0
    filter_gain: float = 0.65


class ClassicalOpNav:
    """Estimate a bearing from image brightness and a spherical correction."""

    def __init__(self, sensor=None, config=None):
        """Retain instrument calibration only, excluding renderer scene truth."""
        self.sensor, self.config = (sensor or CameraCalibration()).calibration(), config or OpNavConfig()
        self.previous = None

    def process(self, frame, q_est, w_est, sun_direction_i, bearing_omega_i=None,
                predicted_pixels=None, association_radius_pixels=None, bad_pixel_mask=None):
        """Process measured pixels, optionally associating against an onboard prior.

        A supplied calibration mask is measured evidence, never a plant defect
        mask. The selected region is retained only for external truth auditing.
        """
        cfg, sensor = self.config, self.sensor
        pixels = frame.image_e
        # Remove isolated hot pixels, not a diagnosed detector region or truth mask.
        smooth = median_filter(np.where(bad_pixel_mask, np.median(pixels), pixels)
                               if bad_pixel_mask is not None else pixels, size=3)
        background = float(np.median(smooth))
        weights = np.maximum(smooth-background, 0.)
        connected, count = label(weights > cfg.signal_threshold_sigma*sensor.read_noise_e)
        self.last_region = np.zeros_like(pixels, dtype=bool)
        reason = 'no_blob'
        cx, cy = sensor.center_pixels
        center = np.array([cx, cy])
        radius = snr = brightness = sharpness = saturation = innovation = 0.
        q_end = rotation_matrix(q_est)
        q_mid = q_end @ Rotation.from_rotvec(-to_numpy(w_est)*frame.exposure_s/2).as_matrix()
        bearing_i = q_mid[:, 0]
        valid = False
        epoch = frame.time_s-frame.exposure_s/2
        omega = np.zeros(3) if bearing_omega_i is None else bearing_omega_i
        if count:
            sums = np.bincount(connected.ravel(), weights=weights.ravel())
            sums[0] = 0.
            selected = int(sums.argmax())
            if predicted_pixels is not None:
                yy, xx = np.indices(pixels.shape)
                cx_all = np.bincount(connected.ravel(), weights=(weights*xx).ravel())/np.maximum(sums, 1e-12)
                cy_all = np.bincount(connected.ravel(), weights=(weights*yy).ravel())/np.maximum(sums, 1e-12)
                distance = np.linalg.norm(np.column_stack((cx_all, cy_all))-predicted_pixels, axis=1)
                sizes = np.bincount(connected.ravel())
                distance[(sizes < cfg.minimum_blob_pixels) | (sums <= 0)] = np.inf
                selected = int(distance.argmin())
                if distance[selected] > (association_radius_pixels or sensor.width/2):
                    selected = 0
            region = (connected == selected) & (connected > 0)
            self.last_region = region
            y, x = np.nonzero(region)
            if len(x) >= cfg.minimum_blob_pixels:
                values = weights[region]
                total = float(values.sum())
                center = np.array([np.dot(x, values), np.dot(y, values)])/total
                raw_bearing = unit([1., (center[0]-cx)/sensor.fx,
                                       -(center[1]-cy)/sensor.fy])
                sun_body = unit(q_mid.T @ unit(sun_direction_i))
                phase = np.arccos(np.clip(np.dot(-raw_bearing, sun_body), -1., 1.))
                # Visible illuminated area of a projected sphere. Unknown shape
                # is explicitly represented in covariance rather than supplied.
                radius = np.sqrt(len(x)/(np.pi*max((1+np.cos(phase))/2, .05)))
                sun_image = np.array([sun_body[1], -sun_body[2]])
                center -= radius*lambert_centroid_fraction(phase)*unit(sun_image)
                ray = unit([1., (center[0]-cx)/sensor.fx,
                                -(center[1]-cy)/sensor.fy])
                bearing_i = unit(q_mid @ ray)
                brightness = float(np.mean(values))
                snr = brightness/np.sqrt(brightness+sensor.read_noise_e**2)
                saturation = float(np.mean(pixels[region] >= .98*sensor.full_well_e))
                gy, gx = np.gradient(smooth)
                sharpness = float(np.sum(gx*gx+gy*gy)/max(np.sum(weights*weights), 1.))
                valid, reason = snr >= cfg.minimum_snr, 'measured'
                if self.previous is not None and self.previous.valid:
                    propagated = Rotation.from_rotvec(omega*(epoch-self.previous.epoch_s)).apply(self.previous.bearing_i)
                    innovation = float(np.arccos(np.clip(np.dot(bearing_i, propagated), -1., 1.)))
                    # Association only across fresh nearby epochs. A long loss
                    # must permit reacquisition at a new bearing.
                    age = frame.time_s-self.previous.time_s
                    if age < cfg.maximum_age_s and innovation > np.deg2rad(sensor.fov_deg)*.75:
                        valid, reason = False, 'association'
                    elif age < cfg.maximum_age_s:
                        bearing_i = unit(cfg.filter_gain*bearing_i+(1-cfg.filter_gain)*propagated)
        sigma_px = np.hypot(1/max(snr, 1.), cfg.shape_error_fraction*radius)
        result = OpticalEstimate(frame.time_s, bool(valid), tuple(bearing_i),
                                 (float((sigma_px/sensor.fx)**2), float((sigma_px/sensor.fy)**2)),
                                 tuple(center), radius, brightness, snr, saturation,
                                 sharpness, innovation, reason, epoch)
        self.previous = result
        return result


@dataclass
class OpNavInputs:
    """Measured image, estimated attitude and coarse navigation context."""
    frame: InputPort[ImageFrame] = input_port(ImageFrame)
    q_est: InputPort[np.ndarray] = input_port(np.ndarray)
    w_est: InputPort[np.ndarray] = input_port(np.ndarray)
    sun_direction_i: InputPort[np.ndarray] = input_port(np.ndarray)
    coarse_position: InputPort[np.ndarray] = input_port(np.ndarray)
    coarse_velocity: InputPort[np.ndarray] = input_port(np.ndarray)


@dataclass
class OpNavOutputs:
    """Classical image-derived bearing available to navigation and guidance."""
    estimate: OutputPort[OpticalEstimate] = output_port(OpticalEstimate)


class NodeClassicalOpNav(Node[OpNavInputs, OpNavOutputs, EmptySpec, OpNavConfig]):
    """Process each camera acquisition once, preserving its measurement epoch."""
    Inputs, Outputs, Config = OpNavInputs, OpNavOutputs, OpNavConfig

    def __init__(self, sensor_config=None, config=None, **kwargs):
        """Initialize calibration and the fresh-frame guard."""
        super().__init__(config=config or OpNavConfig(), **kwargs)
        self.processor = ClassicalOpNav(sensor_config, self.config)
        self.last_frame_time = -np.inf

    def update(self, sim_time):
        """Consume a fresh frame and propagate coarse bearing rate if available."""
        values = [getattr(self.i, k).read().value for k in ('frame', 'q_est', 'w_est', 'sun_direction_i')]
        frame = values[0]
        if any(v is None for v in values) or frame.time_s <= self.last_frame_time:
            return
        self.last_frame_time = frame.time_s
        if not frame.shutter_open:
            return
        position, velocity = self.i.coarse_position.read().value, self.i.coarse_velocity.read().value
        omega = None
        if position is not None and velocity is not None:
            p, v = to_numpy(position), to_numpy(velocity)
            omega = np.cross(p, v)/max(np.dot(p, p), 1.)
        self.o.estimate.write(self.processor.process(*values, bearing_omega_i=omega), sim_time)


@dataclass
class OpticalPointingInputs:
    """Navigation estimates and commanded settings for optical pointing."""
    tracking_enabled: InputPort[bool] = input_port(bool)
    estimate: InputPort[OpticalEstimate] = input_port(OpticalEstimate)
    q_est: InputPort[np.ndarray] = input_port(np.ndarray)
    coarse_q_cmd: InputPort[np.ndarray] = input_port(np.ndarray)
    coarse_position: InputPort[np.ndarray] = input_port(np.ndarray)
    coarse_velocity: InputPort[np.ndarray] = input_port(np.ndarray)
    sun_direction_i: InputPort[np.ndarray] = input_port(np.ndarray)
    detector_offset_rad: InputPort[np.ndarray] = input_port(np.ndarray)


class NodeOpticalPointing(Node[OpticalPointingInputs, NodeTrackingGuidanceOutputs, EmptySpec, OpNavConfig]):
    """Choose coarse or fresh optical pointing with measured-rate feedforward."""
    Inputs, Outputs, Config = OpticalPointingInputs, NodeTrackingGuidanceOutputs, OpNavConfig

    def update(self, sim_time):
        """Form a pointing command at the current guidance epoch."""
        q = self.i.q_est.read().value
        coarse = self.i.coarse_q_cmd.read().value
        estimate = self.i.estimate.read().value
        if q is None or coarse is None:
            return
        matrix = rotation_matrix(q)
        enabled = self.i.tracking_enabled.read().value
        active = enabled is None or bool(enabled)
        fine = bool(active and estimate is not None and estimate.valid
                    and 0 <= sim_time-estimate.time_s <= self.config.maximum_age_s)
        command = to_numpy(coarse) if active else to_numpy(q)
        rate_body = np.zeros(3)
        error = 0.
        position, velocity = self.i.coarse_position.read().value, self.i.coarse_velocity.read().value
        omega_i = np.zeros(3)
        if active and position is not None and velocity is not None:
            p, v = to_numpy(position), to_numpy(velocity)
            omega_i = np.cross(p, v)/max(np.dot(p, p), 1.)
            # Coarse acquisition must follow a moving target too. Zero-rate
            # damping otherwise leaves a steady angular lag outside a narrow FOV.
            # Controller subtracts measured rates in the CURRENT body frame;
            # the final target frame can have a different roll during acquisition.
            rate_body = matrix.T @ omega_i
        if active:
            # Coarse and optical modes share the Sun-projected roll convention.
            # Acquisition/loss must not request a large roll reversal each time.
            x = (unit(Rotation.from_rotvec(omega_i*(sim_time-estimate.epoch_s)).apply(estimate.bearing_i))
                 if fine else rotation_matrix(coarse)[:, 0])
            sun = self.i.sun_direction_i.read().value
            sun = matrix[:, 2] if sun is None else unit(to_numpy(sun))
            z = sun-np.dot(sun, x)*x
            if np.linalg.norm(z) < 1e-8:
                z = matrix[:, 2]-np.dot(matrix[:, 2], x)*x
            y = unit(np.cross(unit(z), x))
            z = unit(np.cross(x, y))
            target_matrix = np.column_stack((x, y, z))
            offset = self.i.detector_offset_rad.read().value
            if offset is not None:
                # Shift target physically on detector; no image-only crop trick.
                dy, dz = to_numpy(offset)
                target_matrix = target_matrix @ Rotation.from_rotvec([0., dz, -dy]).as_matrix()
            command = Rotation.from_matrix(target_matrix).as_quat()[[3, 0, 1, 2]]
            if np.dot(command, to_numpy(q)) < 0:
                command *= -1
            error = float(np.rad2deg(np.arccos(np.clip(np.dot(matrix[:, 0], x), -1., 1.))))
            rate_body = matrix.T @ omega_i
        self.o.q_cmd.write(command, sim_time)
        self.o.w_cmd.write(rate_body, sim_time)
        self.o.look_dir_cmd.write(rotation_matrix(command)[:, 0], sim_time)
        self.o.fine_acquired.write(fine, sim_time)
        self.o.mode.write('fine' if fine else ('coarse' if active else 'standby'), sim_time)
        self.o.target_error_deg.write(error, sim_time)  # Measured, not truth error.
        self.o.fine_noise_deg.write(0., sim_time)
