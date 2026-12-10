"""Small imaging plant and estimator nodes for detector-region recovery.

A prescribed two-angle encounter replaces full spacecraft dynamics. The camera
receives plant truth; the controller receives an independently noisy prior and
attitude estimate. No node supplies asteroid-relative truth to navigation.
"""

from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.special import ndtr
from scipy.stats import poisson
from syssim.core import Node, InputPort, OutputPort, input_port, output_port
from .measurement import ImageFrame
from .opnav import OpticalEstimate


def attitude(bearing):
    """Turn a small inertial bearing into a scalar-first camera quaternion."""
    return Rotation.from_rotvec([0., -bearing[1], bearing[0]]).as_quat()[[3, 0, 1, 2]]


@dataclass
class GeometryOutputs:
    """True camera position/rate and known solar direction for rendering."""
    position: OutputPort[np.ndarray] = output_port(np.ndarray)
    velocity: OutputPort[np.ndarray] = output_port(np.ndarray)
    sun: OutputPort[np.ndarray] = output_port(np.ndarray)


class EncounterGeometry(Node):
    """Prescribe angular motion and linear range change without orbit dynamics."""
    Outputs = GeometryOutputs

    def __init__(self, bearing, rate, distance, sun, *, range_rate=0., range_stop_s=np.inf, **kwargs):
        """Store prescribed plant state, separate from any onboard estimate."""
        super().__init__(**kwargs)
        self.bearing, self.rate = np.asarray(bearing), np.asarray(rate)
        self.distance, self.sun = distance, np.asarray(sun)
        self.range_rate = float(range_rate)
        self.range_stop_s = float(range_stop_s)

    def update(self, sim_time):
        """Publish exposure-end position and its derivative in inertial axes."""
        distance = self.distance+min(sim_time, self.range_stop_s)*self.range_rate
        if distance <= 0:
            raise ValueError('The prescribed encounter crossed the asteroid origin')
        ray = np.r_[1., self.bearing+sim_time*self.rate]
        self.o.position.write(-distance*ray, sim_time)
        radial = self.range_rate if sim_time < self.range_stop_s else 0.
        self.o.velocity.write(-radial*ray-distance*np.r_[0., self.rate], sim_time)
        self.o.sun.write(self.sun, sim_time)


@dataclass
class PointingInputs:
    """Held initial pointing, requested pointing, and maneuver completion time."""
    command: InputPort[np.ndarray] = input_port(np.ndarray)
    ready_at: InputPort[float] = input_port(float)


@dataclass
class PointingOutputs:
    """Actual attitude for the plant and independently imperfect sensor attitude."""
    q: OutputPort[np.ndarray] = output_port(np.ndarray)
    q_est: OutputPort[np.ndarray] = output_port(np.ndarray)
    w: OutputPort[np.ndarray] = output_port(np.ndarray)


class PointingConfiguration(Node):
    """Apply each command after its declared settling time, without torque dynamics."""
    Inputs, Outputs = PointingInputs, PointingOutputs

    def __init__(self, initial, rate, attitude_bias, *, track_after=0., **kwargs):
        """Configure initial boresight, tracking feedforward, and sensor error."""
        super().__init__(**kwargs)
        self.initial, self.rate, self.bias = np.asarray(initial), np.asarray(rate), np.asarray(attitude_bias)
        self.track_after = float(track_after)

    def initialize(self):
        """Reset the last settled pointing between independent encounters."""
        self.settled = self.initial.copy()

    def update(self, sim_time):
        """Publish the settled command; acquisitions are inhibited during motion."""
        if sim_time >= self.i.ready_at.read().value:
            self.settled = np.asarray(self.i.command.read().value)
        # Hold inertially during the diagnostic burst. Afterward, inhibit
        # exposures during each move and retain the previous settled command.
        angles = self.settled+max(sim_time, self.track_after)*self.rate
        rate = self.rate if sim_time >= self.track_after else np.zeros(2)
        self.o.q.write(attitude(angles), sim_time)
        self.o.q_est.write(attitude(angles+self.bias), sim_time)
        self.o.w.write(np.array([0., -rate[1], rate[0]]), sim_time)


def dark_moments(exposure_s, dark_e_s, read_noise_e):
    """Predict clipped Poisson-plus-Gaussian dark statistics independently.

    Zero clipping gives a nonzero dark-image mean even at negligible dark
    current. Include it instead of falsely diagnosing every nominal detector.
    The study's nominal dark level is far below full well.
    """
    mu = exposure_s*dark_e_s
    k = np.arange(max(2, int(poisson.ppf(1-1e-12, mu))+1))
    weights = poisson.pmf(k, mu)
    if read_noise_e == 0:
        return mu, mu
    z = k/read_noise_e
    density = np.exp(-z*z/2)/np.sqrt(2*np.pi)
    first = read_noise_e*density+k*ndtr(z)
    second = (k*k+read_noise_e**2)*ndtr(z)+k*read_noise_e*density
    mean = float(weights@first)
    return mean, float(weights@second-mean*mean)


@dataclass
class DarkInputs:
    """Measured frame only; no defect mask or scene truth."""
    frame: InputPort[ImageFrame] = input_port(ImageFrame)


@dataclass
class DarkOutputs:
    """Detector-cell means and spatial noise variances."""
    statistics: OutputPort[np.ndarray] = output_port(np.ndarray)


class DarkFrameStatistics(Node):
    """Collect distinct shutter-closed measurements for regional diagnosis."""
    Inputs, Outputs = DarkInputs, DarkOutputs

    def __init__(self, *, grid=6, **kwargs):
        """Use the same spatial resolution as every capability evidence arm."""
        super().__init__(**kwargs)
        self.grid = grid

    def initialize(self):
        """Clear burst history between independent episodes or replays."""
        self.frames, self.statistics, self.last_time = [], [], -np.inf

    def update(self, sim_time):
        """Append each dark exposure once, keeping measured noise variability."""
        frame = self.i.frame.read().value
        if frame is None or frame.shutter_open or frame.time_s <= self.last_time:
            return
        self.last_time = frame.time_s
        stats = cell_statistics(frame.image_e, self.grid)
        self.frames.append(frame.image_e)
        self.statistics.append(stats)
        self.o.statistics.write(stats, sim_time)


def cell_statistics(image, grid=6):
    """Reduce measured pixels into row-major cells without using scene masks."""
    height, width = image.shape
    if height % grid or width % grid:
        raise ValueError('Detector dimensions must be divisible by the evidence grid')
    cells = image.reshape(grid, height//grid, grid, width//grid).transpose(0, 2, 1, 3)
    return np.stack((cells.mean(axis=(2, 3)), cells.var(axis=(2, 3), ddof=1)), axis=-1).reshape(-1, 2)


@dataclass
class NavigationInputs:
    """A classical image measurement plus executive permission to use it."""
    measurement: InputPort[OpticalEstimate] = input_port(OpticalEstimate)
    enabled: InputPort[bool] = input_port(bool)
    ready_at: InputPort[float] = input_port(float)


@dataclass
class NavigationOutputs:
    """Pre-update prediction and posterior; diagnostic code uses the former."""
    prediction: OutputPort[np.ndarray] = output_port(np.ndarray)
    estimate: OutputPort[np.ndarray] = output_port(np.ndarray)


class NavigationFilter(Node):
    """Four-state constant-rate Kalman estimator with common acquisition gates."""
    Inputs, Outputs = NavigationInputs, NavigationOutputs

    def __init__(self, prior, covariance, *, gate_rad=.003, exposure_s=.005, **kwargs):
        """Store an uncertain onboard prior and a common innovation envelope."""
        super().__init__(**kwargs)
        self.prior, self.initial_covariance = np.asarray(prior), np.asarray(covariance)
        self.gate_rad, self.exposure_s = gate_rad, exposure_s

    def initialize(self):
        """Reset estimate, covariance, and observation accounting."""
        self.x, self.p = self.prior.copy(), self.initial_covariance.copy()
        self.time, self.last_frame = 0., -np.inf
        self.accepted, self.events = [], []

    def update(self, sim_time):
        """Propagate, check a fresh measurement against its prior, then update."""
        dt = sim_time-self.time
        transition = np.eye(4)
        transition[:2, 2:] = np.eye(2)*dt
        self.x, self.p = transition@self.x, transition@self.p@transition.T
        self.time = sim_time
        self.o.prediction.write(self.x.copy(), sim_time)
        m = self.i.measurement.read().value
        if m is not None and m.time_s > self.last_frame:
            self.last_frame = m.time_s
            # The image is at its midpoint, whereas x is at receipt time.
            h = np.c_[np.eye(2), np.eye(2)*(m.epoch_s-sim_time)]
            bearing = np.array(m.bearing_i)[1:]/m.bearing_i[0]
            residual = bearing-h@self.x
            fresh = (m.time_s-self.exposure_s >= self.i.ready_at.read().value-1e-9
                     and 0 <= sim_time-m.time_s <= .11)
            accepted = bool(self.i.enabled.read().value and fresh and m.valid and m.saturation < .1
                            and np.isfinite(residual).all() and np.linalg.norm(residual) <= self.gate_rad)
            self.events.append(dict(time=float(sim_time), accepted=accepted, fresh=bool(fresh),
                                    innovation_rad=float(np.linalg.norm(residual)), valid=bool(m.valid)))
            if accepted:
                r = np.diag(np.maximum(m.covariance_rad2, 1.e-8))
                gain = np.linalg.solve(h@self.p@h.T+r, h@self.p).T
                self.x += gain@residual
                identity = np.eye(4)-gain@h
                self.p = identity@self.p@identity.T+gain@r@gain.T
                self.accepted.append(float(sim_time))
        self.o.estimate.write(self.x.copy(), sim_time)
