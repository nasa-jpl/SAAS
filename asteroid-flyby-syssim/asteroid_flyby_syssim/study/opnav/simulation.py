"""Physical continuous-placement experiments with an explicit inference boundary.

Only Observations enters a planner. Mesh identity, healthy partners, true detector
maps, future measurements and outcome traces stay in Dataset/scene metadata.
DS1 optical failures motivate the causal loop, not these experimental constants:
https://descanso.jpl.nasa.gov/DPSummary/DS1_Navigation_Primary.pdf, section 5.2.2.
"""
from dataclasses import dataclass, asdict, fields
from pathlib import Path
import json
import numpy as np
from syssim.core import NodeSystem
from ...nodes.imaging.camera import CameraConfig, MitsubaCamera, NodeAsteroidCamera
from ...nodes.imaging.tracking import (FlybyTrajectory, TrackingPointing, TrackingOpNav,
                                      TrackingFilter, reference, angles)
from ...nodes.imaging.reconfiguration import DarkFrameStatistics, cell_statistics
from ...faults.detector import CameraDarkCurrentFault, CameraPhotosensitivityFault
from .recovery import RecoveryExecutive
from .optimizer import sample_placements

FORMAT = 'opnav-continuous-v3.1'


@dataclass
class StudyConfig:
    """Frozen physical defaults, common numerical budgets, and scientific gates."""
    width: int = 96
    grid: int = 6
    spp: int = 32
    fov_deg: float = 3.
    exposure_s: float = .005
    dark_exposure_s: float = .05
    dark_current_e_s: float = .05
    read_noise_e: float = 4.
    dt_s: float = .1
    decision_s: float = 2.7
    settle_s: float = .25
    tolerance_rad: float = .001
    bearing_gate_rad: float = .003
    pointing_gate_rad: float = .0003
    dark_sigma: float = 5.
    risk_limit: float = .05
    optimizer_budget: int = 256
    optimizer_resolution: float = .25
    optimizer_seed: int = 4101
    pilot: int = 128
    development: int = 16
    train: int = 512
    validation: int = 256
    test: int = 512
    updates: int = 1600
    learning_rate: float = .002
    seeds: tuple = (11, 22, 33)
    variant: str = 'cuda_ad_rgb'

    @property
    def focal_pixels(self):
        """Return calibrated focal length in native detector pixels."""
        return self.width/(2*np.tan(np.deg2rad(self.fov_deg)/2))

    @property
    def history_times(self):
        """Keep three shared pre-recovery science measurements."""
        return np.array([.1, 1.1, 2.1])

    @property
    def dark_times(self):
        """Charge the same five shutter-closed exposures to every method."""
        return np.arange(22, 27)*.1


@dataclass
class Observations:
    """Single-episode measurements and uncertain onboard forecasts only."""
    images: np.ndarray
    dark_statistics: np.ndarray
    innovation: np.ndarray
    attitude_error: np.ndarray
    covariance: np.ndarray
    residual: np.ndarray
    placement: np.ndarray
    radii: np.ndarray
    centroids: np.ndarray
    coverage: np.ndarray
    radii_forecast: np.ndarray
    ephemeris: np.ndarray
    slots: np.ndarray
    cadence: float
    slew_rad_s: float
    brightness: float
    snr: float

    @property
    def features(self):
        """Normalize measured context without exposing body identity or true fields."""
        return np.nan_to_num(np.r_[np.log1p(self.brightness)/10, np.log1p(self.snr)/5,
            self.radii/96, self.innovation.ravel()/.003, self.residual[:2]/.003,
            self.residual[2:]*self.cadence/.003, self.attitude_error/.0003,
            self.radii_forecast[[0, -1]]/96, self.cadence/self.ephemeris[0],
            self.slew_rad_s*self.cadence, self.placement/96]).astype(np.float32)


@dataclass
class Rollout:
    """Truth-evaluated outcome and complete postdecision trace, never planner input."""
    error: float
    lost: bool
    travel: float
    unavailable: float
    times: np.ndarray
    errors: np.ndarray
    centers: np.ndarray
    accepted: np.ndarray
    genuine: np.ndarray
    measurement_errors: np.ndarray
    images: np.ndarray
    events: list

    @property
    def cost(self):
        """Provide the common offline training cost while reporting failure separately."""
        return self.error+.05*self.travel+.10*self.unavailable+10*int(self.lost)

    def summary(self):
        """Export continuous accuracy and physical encounter retention separately."""
        return dict(error=float(self.error), lost=bool(self.lost), travel=float(self.travel),
                    unavailable=float(self.unavailable), cost=float(self.cost),
                    genuine_observations=int((self.accepted & self.genuine).sum()))


def camera_config(config):
    """Retain the validated Mitsuba optics and detector physics."""
    return CameraConfig(width=config.width, fov_deg=config.fov_deg, exposure_s=config.exposure_s,
                        sample_period_s=config.dt_s, dark_current_e_s=config.dark_current_e_s,
                        read_noise_e=config.read_noise_e, solar_band_irradiance_w_m2=1.8,
                        spp=config.spp, variant=config.variant)


def make_scene(index, split, seed, config, radius_m, body):
    """Draw factors before observing outcomes and preserve each named mesh's scale."""
    rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
    while True:
        bins = rng.integers(3, size=5)
        held = int(bins@np.array([1, 2, 3, 5, 7])) % 4 == 0
        if split in ('development', 'pilot') or held == (split == 'compositional'):
            break
    severity, extent, footprint, uncertainty, slew = bins
    side = int([12, 28, 44][extent]*config.width/96)
    center = rng.uniform(.12, .88, 2)*config.width
    lower = np.clip(np.rint(center-side/2).astype(int), 0, config.width-side)
    kind = 1+index % 2
    value = (10**rng.uniform(*[(2.5, 3.3), (3.3, 4.2), (4.2, 5.)][severity]) if kind == 1
             else rng.uniform(*[(.65, .95), (.25, .65), (.02, .25)][severity]))
    peak_radius = [14., 22., 30.][footprint]
    distance = radius_m*config.focal_pixels/peak_radius
    speed = 10000.  # SI encounter speed; experimental default, not a mission fit.
    tau = distance/speed
    duration = tau/2
    cadence = duration/8
    plane = rng.uniform(-.7, .7)
    closest = config.decision_s+duration
    truth = np.array([tau, closest, plane, 0., 0.])
    ephemeris = truth.copy()
    level = [.5, 1., 2.][uncertainty]
    ephemeris[0] *= 1+rng.normal(0., .001*level)
    ephemeris[1] += rng.normal(0., .0003*tau*level)
    ephemeris[3:] += rng.normal(0., .0003*level, 2)
    phase = np.deg2rad(rng.uniform(10., 60.))
    ray = np.r_[1., -.5*np.cos(plane), -.5*np.sin(plane)]
    ray /= np.linalg.norm(ray)
    tangent = np.cross([0., 0., 1.], ray); tangent /= np.linalg.norm(tangent)
    sun = -ray*np.cos(phase)+tangent*np.sin(phase)
    return dict(group=f'{split}-{seed}-{index:05d}', seed=int(seed+index*17), body=body,
                kind=kind, combination=bins.tolist(), rectangle=[*lower.tolist(), *(lower+side).tolist()],
                value=float(value), distance=float(distance), true_ephemeris=truth.tolist(), ephemeris=ephemeris.tolist(),
                cadence=float(cadence), slots=(config.decision_s+cadence*np.arange(1, 9)).tolist(),
                slew_rad_s=float([1.5, 2., 3.][slew]/tau), sun=sun.tolist(),
                placement=[(config.width-1)/2, (config.width-1)/2],
                attitude_error=rng.normal(0., .00002, 2).tolist(), spin_phase_deg=float(rng.uniform(0, 360)))


def build_system(scene, renderer, config, placement):
    """Connect the real syssim feedback graph and scheduled camera parameter fault."""
    cfg = renderer.config
    cfg.rng_seed = scene['seed']; cfg.render_seed = scene['seed']+7
    cfg.spin_phase_deg = scene['spin_phase_deg']
    geometry = FlybyTrajectory(scene['distance'], scene['true_ephemeris'], scene['sun'], name='encounter')
    executive = RecoveryExecutive(scene['placement'], scene['slots'], config, name='recovery')
    executive.selected = np.asarray(placement).copy()
    pointing = TrackingPointing(scene['ephemeris'], cfg, scene['placement'], scene['slew_rad_s'],
                                scene['attitude_error'], config.settle_s, name='pointing')
    camera = NodeAsteroidCamera(config=cfg, renderer=renderer, name='camera')
    opnav = TrackingOpNav(cfg, name='opnav')
    nav = TrackingFilter(scene['ephemeris'], scene['cadence'], config.bearing_gate_rad, name='navigation')
    dark = DarkFrameStatistics(grid=config.grid, name='dark_statistics')
    executive.o.placement >> pointing.i.placement
    nav.o.estimate >> pointing.i.estimate
    nav.o.estimate >> executive.i.estimate
    geometry.o.position >> camera.i.position
    geometry.o.velocity >> camera.i.velocity
    geometry.o.sun >> camera.i.sun_direction_i
    pointing.o.q >> camera.i.q
    pointing.o.w >> camera.i.w
    executive.o.acquire >> camera.i.acquire
    executive.o.shutter_open >> camera.i.shutter_open
    executive.o.exposure >> camera.i.exposure_s
    camera.o.frame >> opnav.i.frame
    camera.o.frame >> dark.i.frame
    pointing.o.q_est >> opnav.i.q_est
    pointing.o.w >> opnav.i.w
    pointing.o.predicted_pixels >> opnav.i.predicted_pixels
    geometry.o.sun >> opnav.i.sun
    opnav.o.measurement >> nav.i.measurement
    pointing.o.ready >> nav.i.ready
    executive.o.searching >> nav.i.searching
    system = NodeSystem()
    for node in (geometry, executive, pointing, camera, opnav, nav, dark):
        system.add_node(node)
    if scene['kind'] == 1:
        system.add_faults(CameraDarkCurrentFault(camera, tuple(scene['rectangle']), scene['value']))
    elif scene['kind'] == 2:
        system.add_faults(CameraPhotosensitivityFault(camera, tuple(scene['rectangle']), scene['value']))
    system.initialize(config.dt_s)
    return system, executive, pointing, camera, opnav, nav, dark


def run_scene(scene, renderer, config, placement, *, preamble_only=False, fallback=False):
    """Render a complete feedback rollout; every counterfactual has its own state."""
    system, executive, pointing, camera, opnav, nav, dark = build_system(scene, renderer, config, placement)
    science, estimates, times, errors = [], [], [], []
    frames, centers, accepted, genuine, measurement_errors, ready_flags = [], [], [], [], [], []
    observation = None
    now = 0.
    endpoints = list(config.history_times)+list(config.dark_times)+[config.decision_s]
    if not preamble_only:
        endpoints += list(scene['slots'])+[scene['slots'][-1]+config.dt_s]
    for endpoint in endpoints:
        # Eight integration intervals per exposure cadence keep long real-scale
        # Ceres encounters cheap, while actual exposure endpoints stay exact.
        limit = .1 if endpoint <= config.decision_s else max(.1, scene['cadence']/8)
        ticks = np.linspace(now, endpoint, max(1, int(np.ceil((endpoint-now)/limit)))+1)[1:]
        for tick in ticks:
            system.step(float(tick-now)); now = float(tick)
            if config.decision_s-1e-8 <= now <= scene['slots'][-1]+1e-8:
                estimate = reference(now, scene['ephemeris'])[0]+nav.x[:2]
                truth = reference(now, scene['true_ephemeris'])[0]
                # Azimuth/elevation differences measure local inertial bearing
                # error; include cos(elevation) instead of penalizing placement.
                delta = (estimate-truth)*[np.cos(truth[1]), 1.]
                times.append(now-config.decision_s); errors.append(float(np.linalg.norm(delta)))
        if np.isclose(config.history_times, endpoint, atol=1e-8, rtol=0).any():
            science.append(camera.o.frame.read().value.image_e)
            estimates.append(opnav.o.measurement.read().value)
        if abs(endpoint-config.decision_s) < 1e-8:
            executive.select(placement, fallback=fallback)
            radii = np.array([m.radius_pixels for m in estimates])
            # Radius growth comes from measured size and a noisy onboard range
            # forecast. Neither the mesh radius nor a plant mask enters inference.
            ep = np.asarray(scene['ephemeris'])
            scale0 = np.sqrt(1+((config.decision_s-ep[1])/ep[0])**2)
            growth = scale0/np.sqrt(1+((np.asarray(scene['slots'])-ep[1])/ep[0])**2)
            innovation = np.array([angles(m.bearing_i)-reference(m.epoch_s, ep)[0] for m in estimates])
            images = np.array([*science, np.mean(dark.frames, axis=0)], np.float32)
            # Compare a measured attitude with the known command. The injected
            # sensor bias remains plant truth and must never be an input feature.
            attitude_residual = pointing.measured_command_error()
            observation = Observations(images, np.asarray(dark.statistics), innovation, attitude_residual,
                nav.p.copy(), nav.x.copy(), np.asarray(scene['placement']), radii,
                np.array([m.centroid_pixels for m in estimates]),
                cell_statistics((images[:3].max(0) > 5*config.read_noise_e).astype(float), config.grid)[:, 0],
                max(radii[-1], 2.)*growth, ep, np.asarray(scene['slots']), scene['cadence'],
                scene['slew_rad_s'], estimates[-1].brightness_e, estimates[-1].snr)
        if np.isclose(scene['slots'], endpoint, atol=1e-8, rtol=0).any():
            frame, truth = camera.o.frame.read().value, camera.o.truth.read().value
            m = opnav.o.measurement.read().value
            fresh = frame is not None and abs(frame.time_s-endpoint) < 1e-8 and frame.shutter_open
            valid = bool(fresh and m is not None and abs(m.time_s-endpoint) < 1e-8 and nav.accepted)
            region = opnav.processor.last_region
            associated = bool(fresh and region.any() and (region & truth.mask).sum()/region.sum() > .5)
            frames.append(frame.image_e if fresh else np.zeros((config.width, config.width)))
            centers.append(truth.center_pixels if fresh else [np.nan, np.nan])
            accepted.append(valid); genuine.append(associated)
            ready_flags.append(bool(pointing.o.ready.read().value))
            measurement_errors.append(angles(m.bearing_i)-reference(m.epoch_s, scene['true_ephemeris'])[0]
                                      if valid else [np.nan, np.nan])
    if preamble_only:
        return observation, None
    t, e = np.asarray(times), np.asarray(errors)
    integrated = float(np.trapezoid(e**2, t)/max(t[-1]-t[0], 1e-12)/config.tolerance_rad**2)
    a, g = np.asarray(accepted), np.asarray(genuine)
    lost = not bool((a[-2:] & g[-2:]).all())
    result = Rollout(integrated, lost, pointing.travel/np.deg2rad(config.fov_deg),
                     float(1-np.mean(ready_flags)), t, e, np.asarray(centers), a, g,
                     np.asarray(measurement_errors), np.asarray(frames, np.float32), executive.events)
    return observation, result


def detector_response(scene, config):
    """Produce offline field labels; this helper is prohibited from inference."""
    response = np.ones((config.width, config.width))
    x0, y0, x1, y1 = scene['rectangle']
    if scene['kind'] == 2:
        response[y0:y1, x0:x1] = scene['value']
    return cell_statistics(response, config.grid)[:, 0]


@dataclass
class Dataset:
    """Grouped observations and independently rendered continuous counterfactuals."""
    observations: list
    placements: np.ndarray
    outcomes: np.ndarray
    measurement_errors: np.ndarray
    accepted: np.ndarray
    response: np.ndarray
    metadata: dict

    def save(self, path):
        """Version caches explicitly; metadata and truth targets remain separate."""
        path = Path(path)
        arrays = {'obs_'+f.name: np.asarray([getattr(o, f.name) for o in self.observations]) for f in fields(Observations)}
        arrays.update({name: getattr(self, name) for name in ('placements', 'outcomes', 'measurement_errors', 'accepted', 'response')})
        np.savez_compressed(path, **arrays)
        path.with_suffix('.json').write_text(json.dumps(self.metadata, indent=2))

    @classmethod
    def load(cls, path):
        """Reject old fixed-action caches instead of silently reinterpreting them."""
        meta = json.loads(Path(path).with_suffix('.json').read_text())
        if meta['format'] != FORMAT:
            raise ValueError('Incompatible continuous-tracking cache')
        with np.load(path) as a:
            obs = [Observations(**{f.name: a['obs_'+f.name][i] for f in fields(Observations)}) for i in range(len(a['obs_images']))]
            return cls(obs, *(a[k] for k in ('placements', 'outcomes', 'measurement_errors', 'accepted', 'response')), meta)

    def take(self, indices):
        """Keep paired scene branches and counterfactual arrays aligned."""
        indices = np.asarray(indices, int)
        meta = {**self.metadata, 'scenes': [self.metadata['scenes'][i] for i in indices]}
        meta['groups'] = len({s['group'] for s in meta['scenes']})
        return Dataset([self.observations[i] for i in indices], *(getattr(self, k)[indices] for k in
                       ('placements', 'outcomes', 'measurement_errors', 'accepted', 'response')), meta)

    def groups(self, count):
        """Select nested independent groups; healthy/damaged partners never split."""
        ids = list(dict.fromkeys(s['group'] for s in self.metadata['scenes']))[:count]
        return self.take([i for i, s in enumerate(self.metadata['scenes']) if s['group'] in ids])


def generate(body, split, count, seed, config, power=4, progress=None, checkpoint=None):
    """Render fixed counterfactual banks without querying a policy or filtering failures."""
    bodies = ('Ceres', 'Vesta') if body == 'pilot' else (body,)
    renderers = {name: MitsubaCamera(name, camera_config(config)) for name in bodies}
    obs, points, outcomes, errors, accepted, labels, scenes = [], [], [], [], [], [], []
    if checkpoint is not None and Path(checkpoint).exists():
        prior = Dataset.load(checkpoint)
        if prior.metadata['seed'] != seed or prior.metadata['study'] != json.loads(json.dumps(asdict(config))) or prior.placements.shape[1] != 2**power+2:
            raise ValueError('Checkpoint configuration or sample bank mismatch')
        obs = prior.observations; points = list(prior.placements); outcomes = list(prior.outcomes)
        errors = list(prior.measurement_errors); accepted = list(prior.accepted); labels = list(prior.response)
        scenes = prior.metadata['scenes']
    for i in range(len(scenes)//2, count):
        name = bodies[(i//2) % len(bodies)]
        renderer = renderers[name]
        base = make_scene(i, split, seed, config, renderer.asset.radius_m, name)
        for kind in (0, base['kind']):
            scene = {**base, 'kind': kind, 'id': base['group']+('/healthy' if kind == 0 else '/damaged')}
            bank = sample_placements(config.width, scene['placement'], power=power, seed=config.optimizer_seed)
            rows = [run_scene(scene, renderer, config, point) for point in bank]
            obs.append(rows[0][0]); points.append(bank)
            outcomes.append([[r.error, float(r.lost), r.travel, r.unavailable] for _, r in rows])
            errors.append([r.measurement_errors for _, r in rows]); accepted.append([r.accepted for _, r in rows])
            labels.append(detector_response(scene, config)); scenes.append(scene)
        data = Dataset(obs, np.asarray(points), np.asarray(outcomes), np.asarray(errors), np.asarray(accepted), np.asarray(labels),
            dict(format=FORMAT, body=body, split=split, groups=i+1, seed=seed, study=asdict(config), scenes=scenes,
                 assets={n: r.asset.metadata for n, r in renderers.items()}))
        if checkpoint is not None:
            data.save(checkpoint)
        if progress is not None:
            progress(i+1, count)
    return data
