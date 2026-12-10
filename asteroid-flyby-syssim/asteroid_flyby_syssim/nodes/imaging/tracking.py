"""Small closed-loop flyby, pointing and navigation nodes.

DS1's Braille encounter linked detector response and false image tracking to
missed encounter imagery: https://descanso.jpl.nasa.gov/DPSummary/DS1_Navigation_Primary.pdf,
sections 5.2.2-5.2.3. This kinematic plant models that causal mechanism, not DS1.
Rosetta's 2016 star-tracker event motivates the distinction between losing an
observation and losing attitude control: https://blogs.esa.int/rosetta/2016/05/30/rosetta-safe-mode-5-km-from-comet/.
Our ordinary attitude sensor remains operational.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial.transform import Rotation
from syssim.core import Node, NodeDifferential, InputPort, OutputPort, input_port, output_port
from .reconfiguration import GeometryOutputs, PointingOutputs
from .measurement import ImageFrame, rotation_matrix
from .opnav import ClassicalOpNav, OpNavConfig, OpticalEstimate


def angles(ray):
    """Convert inertial rays to azimuth/elevation without a small-angle quotient."""
    ray = np.asarray(ray)
    return np.stack((np.arctan2(ray[..., 1], ray[..., 0]),
                     np.arctan2(ray[..., 2], np.hypot(ray[..., 0], ray[..., 1]))), -1)


def quaternion(a):
    """Map azimuth/elevation into the camera's +X-boresight attitude."""
    return Rotation.from_euler('ZY', [a[0], -a[1]]).as_quat()[[3, 0, 1, 2]]


def reference(time, ephemeris):
    """Evaluate a prescribed straight-line ephemeris and analytic angular rate.

    Ephemeris contains time scale b/v, closest-approach time, flyby plane angle,
    and two attitude-independent angular offsets. The onboard version is noisy.
    """
    tau, closest, plane, az, el = ephemeris
    s = (np.asarray(time)-closest)/tau
    y, z = s*np.cos(plane), s*np.sin(plane)
    a = np.stack((np.arctan2(y, np.ones_like(y))+az,
                  np.arctan2(z, np.sqrt(1+y*y))+el), -1)
    dy, dz = np.cos(plane)/tau, np.sin(plane)/tau
    rate = np.stack((dy/(1+y*y), (dz*np.sqrt(1+y*y)-z*y*dy/np.sqrt(1+y*y))/(1+y*y+z*z)), -1)
    return a, rate


class FlybyTrajectory(Node):
    """Prescribe straight-line relative translation at the mesh's physical scale."""
    Outputs = GeometryOutputs

    def __init__(self, distance, ephemeris, sun, **kwargs):
        """Keep true ephemeris solely in the rendering plant."""
        super().__init__(**kwargs)
        self.distance, self.ephemeris, self.sun = distance, np.asarray(ephemeris), sun

    def update(self, sim_time):
        """Publish SI position/velocity and known solar direction."""
        tau, closest, plane = self.ephemeris[:3]
        direction = np.array([0., np.cos(plane), np.sin(plane)])
        self.o.position.write(-self.distance*(np.array([1., 0., 0.])+(sim_time-closest)/tau*direction), sim_time)
        self.o.velocity.write(-self.distance/tau*direction, sim_time)
        self.o.sun.write(np.asarray(self.sun), sim_time)


@dataclass
class TrackingState:
    """Onboard residual state/covariance about an independently supplied ephemeris."""
    time: float
    residual: np.ndarray
    covariance: np.ndarray
    measurement_time: float = -np.inf
    accepted: bool = False
    innovation: float = 0.


@dataclass
class TrackingPointingInputs:
    """Prior-epoch navigation feedback and continuously selected film coordinates."""
    estimate: InputPort[TrackingState] = input_port(TrackingState)
    placement: InputPort[np.ndarray] = input_port(np.ndarray)


@dataclass
class TrackingPointingOutputs(PointingOutputs):
    """Camera attitudes/rate plus a timestamped exposure-readiness condition."""
    ready: OutputPort[bool] = output_port(bool)
    predicted_pixels: OutputPort[np.ndarray] = output_port(np.ndarray)


class TrackingPointing(NodeDifferential):
    """Integrate bounded pointing motion using only previous-epoch navigation."""
    Inputs, Outputs = TrackingPointingInputs, TrackingPointingOutputs

    def __init__(self, ephemeris, camera, initial_pixels, slew_rad_s, bias, settle_s=.25, **kwargs):
        """Set kinematic rate/settling limits without introducing wheel dynamics."""
        self.ephemeris, self.camera = np.asarray(ephemeris), camera
        self.initial_pixels, self.slew, self.bias = np.asarray(initial_pixels), slew_rad_s, np.asarray(bias)
        self.settle_s = settle_s
        initial = reference(0., self.ephemeris)[0]-self.pixel_angle(self.initial_pixels)
        super().__init__(initial_state=initial, **kwargs)

    def pixel_angle(self, pixels):
        """Convert detector coordinates to a small boresight offset with correct signs."""
        return (np.asarray(pixels)-self.camera.center_pixels)/[self.camera.fx, -self.camera.fy]

    def depends(self):
        """Consume the current executive command but previous navigation feedback."""
        source = self.i.placement.source
        return [source.node] if source is not None else []

    def initialize(self):
        """Reset actual attitude, command-change timing and maneuver accounting."""
        self.reset_state(); self.time = 0.; self.changed = -np.inf
        self.command = self.state.copy()
        self.last_pixels = self.initial_pixels.copy(); self.travel = 0.
        self.publish(0., np.zeros(2), True)

    def publish(self, time, rate, ready):
        """Publish actual and measured attitude separately from camera truth."""
        q = quaternion(self.state)
        # Euler-rate conversion is evaluated locally in the body frame.
        dq = Rotation.from_quat(q[[1, 2, 3, 0]]).inv()*Rotation.from_quat(quaternion(self.state+rate*1e-4)[[1, 2, 3, 0]])
        self.o.q.write(q, time); self.o.q_est.write(quaternion(self.state+self.bias), time)
        self.o.w.write(dq.as_rotvec()/1e-4, time)
        self.o.ready.write(bool(ready), time)
        self.o.predicted_pixels.write(self.last_pixels.copy(), time)

    def measured_command_error(self):
        """Compare attitude telemetry with the command, including real slew lag."""
        measured = angles(rotation_matrix(self.o.q_est.read().value)[:, 0])
        return measured-self.command

    def update(self, sim_time):
        """Slew toward the propagated estimate; a new exposure cannot feed itself."""
        dt = sim_time-self.time
        if dt <= 0:
            return
        packet = self.i.estimate.read().value
        desired_pixels = self.i.placement.read().value
        desired_pixels = self.initial_pixels if desired_pixels is None else np.asarray(desired_pixels)
        if np.linalg.norm(desired_pixels-self.last_pixels) > 1e-8:
            self.changed = self.time
            self.travel += np.linalg.norm(self.pixel_angle(desired_pixels)-self.pixel_angle(self.last_pixels))
        self.last_pixels = desired_pixels.copy()
        desired = reference(sim_time, self.ephemeris)[0]-self.pixel_angle(desired_pixels)
        if packet is not None:
            desired += packet.residual[:2]+(sim_time-packet.time)*packet.residual[2:]
        self.command = desired.copy()  # Known onboard command, not true sensor bias.
        delta = desired-self.state
        length = np.linalg.norm(delta)
        actual_delta = delta*min(1., self.slew*dt/max(length, 1e-15))
        self.state = self.state+actual_delta
        ready = (np.linalg.norm(desired-self.state)*self.camera.fx < .5 and sim_time-self.changed >= self.settle_s)
        self.publish(sim_time, actual_delta/dt, ready)
        self.time = sim_time


@dataclass
class TrackingOpNavInputs:
    """Image and measured attitude with a common prediction-based association gate."""
    frame: InputPort[ImageFrame] = input_port(ImageFrame)
    q_est: InputPort[np.ndarray] = input_port(np.ndarray)
    w: InputPort[np.ndarray] = input_port(np.ndarray)
    sun: InputPort[np.ndarray] = input_port(np.ndarray)
    predicted_pixels: InputPort[np.ndarray] = input_port(np.ndarray)


@dataclass
class TrackingOpNavOutputs:
    """The same classical bearing measurement for every recovery policy."""
    measurement: OutputPort[OpticalEstimate] = output_port(OpticalEstimate)


class TrackingOpNav(Node):
    """Associate blobs using telemetry and mask only measured dark defects."""
    Inputs, Outputs = TrackingOpNavInputs, TrackingOpNavOutputs

    def __init__(self, camera, **kwargs):
        """Use no temporal image blend; the explicit navigation filter owns state."""
        super().__init__(**kwargs)
        self.camera = camera
        self.processor = ClassicalOpNav(camera.calibration(), OpNavConfig(filter_gain=1.))

    def initialize(self):
        """Clear frame guard and measured calibration products between episodes."""
        self.last = -np.inf; self.dark = []; self.bad_pixels = None; self.processor.previous = None

    def update(self, sim_time):
        """Process each exposure once; closed-shutter frames update common masking."""
        frame = self.i.frame.read().value
        if frame is None or frame.time_s <= self.last:
            return
        self.last = frame.time_s
        if not frame.shutter_open:
            self.dark.append(frame.image_e)
            if len(self.dark) == 5:
                stack = np.asarray(self.dark)
                baseline = np.median(stack, axis=(1, 2))[:, None, None]
                self.bad_pixels = ((stack-baseline) > 5*self.camera.read_noise_e).sum(0) >= 3
            return
        estimate = self.processor.process(frame, self.i.q_est.read().value, self.i.w.read().value,
            self.i.sun.read().value, predicted_pixels=self.i.predicted_pixels.read().value,
            association_radius_pixels=self.camera.width*.45, bad_pixel_mask=self.bad_pixels)
        self.o.measurement.write(estimate, sim_time)


@dataclass
class TrackingFilterInputs:
    """A measured image bearing and independent pointing readiness."""
    measurement: InputPort[OpticalEstimate] = input_port(OpticalEstimate)
    ready: InputPort[bool] = input_port(bool)
    searching: InputPort[bool] = input_port(bool)


@dataclass
class TrackingFilterOutputs:
    """Timestamped estimates used by the next pointing update."""
    estimate: OutputPort[TrackingState] = output_port(TrackingState)


class TrackingFilter(Node):
    """Estimate four residual angle/rate states about the uncertain ephemeris."""
    Inputs, Outputs = TrackingFilterInputs, TrackingFilterOutputs

    def __init__(self, ephemeris, cadence, gate_rad=.003, **kwargs):
        """Use the same process/noise assumptions and innovation gate in all arms."""
        super().__init__(**kwargs)
        self.ephemeris, self.cadence, self.gate = np.asarray(ephemeris), cadence, gate_rad

    def initialize(self):
        """Reset residuals, uncertainty and distinct-measurement accounting."""
        self.x = np.zeros(4)
        self.p = np.diag([.0008**2]*2+[(.0005/self.cadence)**2]*2)
        self.time = 0.; self.last = -np.inf; self.accepted = False; self.innovation = 0.
        self.events = []; self.was_searching = False; self.publish(0.)

    def publish(self, time):
        """Publish a detached snapshot so downstream history cannot mutate it."""
        self.o.estimate.write(TrackingState(time, self.x.copy(), self.p.copy(), self.last,
                                           self.accepted, self.innovation), time)

    def update(self, sim_time):
        """Propagate, gate at exposure midpoint, then assimilate a fresh bearing."""
        dt = sim_time-self.time
        f = np.eye(4); f[:2, 2:] = dt*np.eye(2)
        g = np.r_[np.eye(2)*dt**2/2, np.eye(2)*dt]
        self.x, self.p = f@self.x, f@self.p@f.T+g@g.T*(.0002/self.cadence**2)**2
        self.time = sim_time
        searching = bool(self.i.searching.read().value)
        if searching and not self.was_searching:
            self.p[:2, :2] += np.eye(2)*np.deg2rad(1.5)**2
        self.was_searching = searching
        m = self.i.measurement.read().value
        if m is not None and m.time_s > self.last:
            self.last = m.time_s
            h = np.c_[np.eye(2), (m.epoch_s-sim_time)*np.eye(2)]
            residual = angles(m.bearing_i)-reference(m.epoch_s, self.ephemeris)[0]-h@self.x
            self.innovation = float(np.linalg.norm(residual))
            fresh = 0 <= sim_time-m.time_s <= .11
            self.accepted = bool(fresh and self.i.ready.read().value and m.valid and m.saturation < .1
                                 and np.isfinite(residual).all()
                                 and self.innovation <= (np.deg2rad(1.5) if searching else self.gate))
            if self.accepted:
                r = np.diag(np.maximum(m.covariance_rad2, 1e-8))
                gain = np.linalg.solve(h@self.p@h.T+r, h@self.p).T
                self.x += gain@residual
                a = np.eye(4)-gain@h
                self.p = a@self.p@a.T+gain@r@gain.T
            self.events.append(dict(time=float(sim_time), accepted=self.accepted, fresh=fresh,
                                    innovation=self.innovation, valid=bool(m.valid)))
        self.publish(sim_time)
