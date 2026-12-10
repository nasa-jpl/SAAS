"""Mitsuba asteroid imaging with camera-only motion blur and measured frames.

This replaces both the old visualization camera and the simplified rasterizer.
The standard path integrator renders real meshes, shadows and a fixed sky.
Scene pose is frozen at the exposure midpoint; only the camera moves during
the shutter. Instrument constants are research assumptions, not flight fits.
"""

from dataclasses import dataclass
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.transform import Rotation, Slerp
from syssim.core import InputPort, Node, NodeParameter, OutputPort, input_port, output_port, parameter

from .measurement import CameraCalibration, ImageFrame, ImageTruth, rotation_matrix
from ..common import to_numpy


@dataclass
class CameraConfig(CameraCalibration):
    """Rendering-plant settings; use calibration() for an onboard processor."""
    sample_period_s: float = 2.
    exposure_s: float = .05
    minimum_exposure_s: float = .001
    maximum_exposure_s: float = .5
    aperture_m: float = .015
    throughput_qe: float = .35
    wavelength_m: float = 600e-9
    solar_band_irradiance_w_m2: float = 18.
    solar_distance_au: float = 1.5
    dark_current_e_s: float = .05
    psf_sigma_pixels: float = .6
    detector_noise: bool = True
    albedo: float = .15
    albedo_contrast: float = 0.
    surface_seed: int = 17
    texture_path: str | None = None
    shape_model_path: str | None = None
    shape_units: str = 'm'
    mesh_points: int = 15000
    shape_lmax: int = 180
    spin_period_s: float = 0.
    spin_phase_deg: float = 0.
    spin_axis_i: tuple[float, float, float] = (0., 0., 1.)
    spp: int = 64
    max_depth: int = 8
    scale_factor: float = .001
    variant: str | None = None
    rng_seed: int = 71
    render_seed: int = 19
    starfield: bool = True
    starfield_path: str | None = None
    # Irradiance represented by a magnitude-zero catalog star in this band.
    star_flux_w_m2: float = 3.6e-10
    asset_directory: str | None = None

    def __post_init__(self):
        """Check instrument, sampling and static-scene assumptions."""
        super().__post_init__()
        positive = (self.sample_period_s, self.exposure_s, self.aperture_m, self.wavelength_m,
                    self.solar_distance_au, self.scale_factor)
        if not np.all(np.isfinite(positive)) or min(positive) <= 0:
            raise ValueError('Camera timing, scale and optical dimensions must be positive')
        if not 0 < self.minimum_exposure_s <= self.exposure_s <= self.maximum_exposure_s:
            raise ValueError('Exposure must lie within positive shutter limits')
        if not np.isclose(self.fx, self.fy):
            raise ValueError('The Mitsuba perspective camera requires square pixels: fx == fy')
        if (type(self.spp) is not int or self.spp < 1 or self.max_depth < 2
                or type(self.mesh_points) is not int or self.mesh_points < 12
                or not 0 <= self.albedo <= 1 or not 0 <= self.albedo_contrast <= 1
                or not 0 <= self.throughput_qe <= 1):
            raise ValueError('Invalid rendering samples, geometry resolution or reflectance')
        axis = np.asarray(self.spin_axis_i, dtype=float)
        if (axis.shape != (3,) or not np.all(np.isfinite(axis)) or np.linalg.norm(axis) == 0
                or not np.isfinite(self.spin_period_s) or self.spin_period_s < 0
                or not np.isfinite(self.spin_phase_deg)):
            raise ValueError('Spin needs a finite nonzero pole, phase and nonnegative period')
        for value in (self.dark_current_e_s, self.psf_sigma_pixels,
                      self.solar_band_irradiance_w_m2, self.star_flux_w_m2):
            if not np.isfinite(value) or value < 0:
                raise ValueError('Detector and illumination rates must be finite and nonnegative')

    @property
    def radiance_to_electrons_per_s(self):
        """Convert band-integrated radiance to electrons using pixel etendue."""
        area = np.pi*(self.aperture_m/2)**2
        photon_energy = 6.62607015e-34*299792458./self.wavelength_m
        return area/(self.fx*self.fy)*self.throughput_qe/photon_energy


def select_mitsuba(variant=None):
    """Select one backend per process, preferring CUDA with LLVM fallback."""
    import drjit as dr
    import mitsuba as mi

    requested = variant or os.environ.get('SYSSIM_MITSUBA_VARIANT')
    if mi.variant() is not None:
        if requested is not None and requested != mi.variant():
            raise ValueError('Run different Mitsuba variants in separate processes')
        return mi
    if requested is None:
        requested = 'cuda_ad_rgb' if dr.has_backend(dr.JitBackend.CUDA) else 'llvm_ad_rgb'
    mi.set_variant(requested)
    return mi


def camera_pose(position, q_wxyz):
    """Construct a rigid Mitsuba pose from +X boresight and +Z-up attitude.

Mitsuba's camera +X points image-left. Its proper basis is body [+Y,+Z,+X];
the published image is horizontally flipped to retain syssim's +Y-right
measurement convention. Truth buffers undergo the same conversion.
    """
    matrix = np.eye(4)
    matrix[:3, :3] = rotation_matrix(q_wxyz)[:, [1, 2, 0]]
    matrix[:3, 3] = np.asarray(position, dtype=float)
    return matrix


def interpolate_pose(start, end, u):
    """Evaluate the same two-pose trajectory in NumPy for reference renders."""
    matrix = np.eye(4)
    matrix[:3, 3] = (1-u)*start[:3, 3] + u*end[:3, 3]
    matrix[:3, :3] = Slerp([0., 1.], Rotation.from_matrix(np.stack([start[:3, :3], end[:3, :3]])))(u).as_matrix()
    return matrix


class MitsubaCamera:
    """Render one fixed asteroid scene from explicit camera shutter endpoints."""

    def __init__(self, asteroid='Eros', config=None, *, asset=None):
        """Load geometry and surface appearance once; create scenes on exposure."""
        from .assets import load_shape, linear_starfield, surface_albedo
        from .motion_sensor import register_sensors

        self.config = config or CameraConfig()
        self.mi = select_mitsuba(self.config.variant)
        register_sensors()
        cfg = self.config
        self.asset = asset or load_shape(asteroid, cfg.shape_model_path, points=cfg.mesh_points,
                                        lmax=cfg.shape_lmax, units=cfg.shape_units)
        self.vertices, self.faces, self.normals = self.asset.vertices, self.asset.faces, self.asset.normals
        self.albedos = surface_albedo(self.vertices, cfg.albedo, cfg.albedo_contrast, cfg.surface_seed)
        self.sky_path = None
        if cfg.starfield:
            self.sky_path = Path(cfg.starfield_path) if cfg.starfield_path else linear_starfield(cfg.asset_directory)
        self._sky_key, self._sky_emitter = None, None
        self._coverage_integrator = self.mi.load_dict({'type': 'asteroid_coverage'})
        self.last_linear_rgb = None

    def asteroid_rotation(self, time_s):
        """Orient body +Z along the configured pole and apply principal spin."""
        cfg = self.config
        z = np.asarray(cfg.spin_axis_i, float)/np.linalg.norm(cfg.spin_axis_i)
        x = np.array([1., 0., 0.])
        if abs(np.dot(x, z)) > .99:
            x = np.array([0., 1., 0.])
        x -= np.dot(x, z)*z
        x /= np.linalg.norm(x)
        basis = np.column_stack((x, np.cross(z, x), z))
        phase = np.deg2rad(cfg.spin_phase_deg)
        if cfg.spin_period_s:
            phase += 2*np.pi*time_s/cfg.spin_period_s
        return basis @ Rotation.from_rotvec([0., 0., phase]).as_matrix()

    def sensor_dict(self, start, end=None, exposure_s=0., *, width=None, height=None, principal=None):
        """Build matching ordinary or moving perspective sensors with SI poses."""
        mi, cfg = self.mi, self.config
        width, height = width or cfg.width, height or cfg.image_height
        cx, cy = cfg.center_pixels if principal is None else principal
        first = start.copy()
        first[:3, 3] *= cfg.scale_factor
        sensor = {'type': 'perspective' if end is None else 'moving_perspective',
                  'fov': float(np.rad2deg(2*np.arctan(width/(2*cfg.fx)))), 'fov_axis': 'x',
                  'near_clip': .01*cfg.scale_factor, 'far_clip': 1e12*cfg.scale_factor,
                  'principal_point_offset_x': (cx-(width-1)/2)/width,
                  'principal_point_offset_y': ((height-1)/2-cy)/height,
                  'film': {'type': 'hdrfilm', 'width': width, 'height': height,
                           'rfilter': {'type': 'box'}},
                  'sampler': {'type': 'independent', 'sample_count': cfg.spp}}
        if end is None:
            sensor['to_world'] = mi.ScalarTransform4f(first)
        else:
            last = end.copy()
            last[:3, 3] *= cfg.scale_factor
            sensor.update(shutter_open=0., shutter_open_time=exposure_s,
                          to_world_start=mi.ScalarTransform4f(first), to_world_end=mi.ScalarTransform4f(last))
        return sensor

    def build_scene(self, sensor, sun_direction, epoch_s, *, coverage=False):
        """Assemble the original path-traced mesh, directional Sun and sky."""
        mi, cfg = self.mi, self.config
        rotation = self.asteroid_rotation(epoch_s)
        vertices = self.vertices @ rotation.T * cfg.scale_factor
        normals = self.normals @ rotation.T
        reflectance = {'type': 'mesh_attribute', 'name': 'vertex_albedo'}
        if cfg.texture_path:
            if self.asset.texcoords is None:
                raise ValueError('A supplied texture requires mesh UV coordinates')
            reflectance = {'type': 'bitmap', 'filename': cfg.texture_path}
        props = mi.Properties()
        props['bsdf'] = mi.load_dict({'type': 'diffuse', 'reflectance': reflectance})
        mesh = mi.Mesh('asteroid', len(vertices), len(self.faces), props,
                       has_vertex_normals=True, has_vertex_texcoords=self.asset.texcoords is not None)
        params = mi.traverse(mesh)
        params['vertex_positions'] = vertices.astype(np.float32).ravel()
        params['vertex_normals'] = normals.astype(np.float32).ravel()
        params['faces'] = self.faces.astype(np.uint32).ravel()
        if self.asset.texcoords is not None:
            params['vertex_texcoords'] = self.asset.texcoords.astype(np.float32).ravel()
        params.update()
        mesh.add_attribute('vertex_albedo', 1, self.albedos.astype(np.float32))
        sun = np.asarray(sun_direction, float)
        if sun.shape != (3,) or not np.all(np.isfinite(sun)) or np.linalg.norm(sun) == 0:
            raise ValueError('Sun direction must be a finite nonzero inertial vector')
        scene = {'type': 'scene', 'sensor': sensor, 'asteroid': mesh,
                 'integrator': self._coverage_integrator if coverage else
                               {'type': 'path', 'max_depth': cfg.max_depth},
                 'sun': {'type': 'directional', 'direction': (-sun/np.linalg.norm(sun)).tolist(),
                         'irradiance': cfg.solar_band_irradiance_w_m2/cfg.solar_distance_au**2}}
        if self.sky_path is not None:
            # Local envmap [-Z,+X,+Y] are inertial [RA0,RA90,north].
            sky = np.eye(4)
            sky[:3, :3] = [[0, 0, -1], [1, 0, 0], [0, 1, 0]]
            path = Path(self.sky_path).resolve()
            stat = path.stat()
            key = (str(path), stat.st_mtime_ns, stat.st_size, cfg.star_flux_w_m2)
            if key != self._sky_key:
                # Keep the uploaded map and its sampling distribution across
                # exposures, rebuilding only when the map or flux scale changes.
                self._sky_emitter = mi.load_dict({'type': 'envmap', 'id': 'sky', 'filename': str(path),
                                                'scale': cfg.star_flux_w_m2,
                                                'to_world': mi.ScalarTransform4f(sky)})
                self._sky_key = key
            # Supplying both emitters as objects preserves Sun/sky sampling order.
            # The Sun is cheap to rebuild and must reflect the current direction.
            scene['sun'] = mi.load_dict(dict(scene['sun'], id='sun'))
            scene['sky'] = self._sky_emitter
        return mi.load_dict(scene)

    def render_exposure(self, start, end, exposure_s, sun_direction, epoch_s=0., *, spp=None, seed=None, coverage=False, scene=None, sensor=None):
        """Render mean radiance or occupancy with optional matching scene and sensor."""
        if sensor is None:
            sensor = self.mi.load_dict(self.sensor_dict(start, end, exposure_s))
        if scene is None:
            scene = self.build_scene(sensor, sun_direction, epoch_s)
        image = np.array(self.mi.render(scene, sensor=sensor,
                                       integrator=self._coverage_integrator if coverage else None,
                                       spp=spp or self.config.spp,
                                       seed=self.config.render_seed if seed is None else seed))
        return np.fliplr(image).copy()

    def render_sharp(self, pose, sun_direction, epoch_s=0., *, spp=None, seed=None):
        """Render the standard perspective reference at one camera pose."""
        scene = self.build_scene(self.sensor_dict(pose), sun_direction, epoch_s)
        image = np.array(self.mi.render(scene, spp=spp or self.config.spp,
                                       seed=self.config.render_seed if seed is None else seed))
        return np.fliplr(image).copy()

    def geometry(self, pose, sun_direction, epoch_s, *, scene=None):
        """Intersect midpoint rays, optionally reusing this epoch's scene."""
        mi, cfg = self.mi, self.config
        sensor = mi.load_dict(self.sensor_dict(pose))
        if scene is None:
            scene = self.build_scene(sensor, sun_direction, epoch_s)
        y, x = np.mgrid[:cfg.image_height, :cfg.width]
        sample = mi.Point2f(((cfg.width-x-.5)/cfg.width).ravel(), ((y+.5)/cfg.image_height).ravel())
        ray, _ = sensor.sample_ray(0., .5, sample, mi.Point2f(.5))
        hit = scene.ray_intersect(ray)
        mask = np.array(hit.is_valid()).reshape(y.shape)
        depth = np.array(hit.t).reshape(y.shape)/cfg.scale_factor
        depth += np.linalg.norm(np.array(ray.o).T/cfg.scale_factor-pose[:3, 3], axis=1).reshape(y.shape)
        depth[~mask] = np.nan
        normals = np.array(hit.n).T.reshape(*y.shape, 3)
        normals[~mask] = np.nan
        return mask, depth, normals

    def _project(self, vertices, pose):
        """Project inertial points into the published detector coordinate system."""
        xyz = (vertices-pose[:3, 3]) @ pose[:3, :3]
        cx, cy = self.config.center_pixels
        valid = xyz[:, 2] > 0
        pixels = np.full((len(xyz), 2), np.nan)
        pixels[valid] = np.column_stack((cx+self.config.fx*xyz[valid, 0]/xyz[valid, 2],
                                         cy-self.config.fy*xyz[valid, 1]/xyz[valid, 2]))
        return pixels

    def expose(self, position, q_wxyz, velocity, angular_velocity, sun_direction, time_s,
               exposure_s=None, dead_region=None, window=None, *, shutter_open=True,
               dark_current_map_e_s=None, photosensitivity_map=None):
        """Generate a measured frame from exposure-end state and constant rates."""
        cfg = self.config
        duration = cfg.exposure_s if exposure_s is None else float(exposure_s)
        if not cfg.minimum_exposure_s <= duration <= cfg.maximum_exposure_s:
            raise ValueError('Requested exposure is outside the instrument shutter limits')
        shape = (cfg.image_height, cfg.width)
        dark = np.full(shape, cfg.dark_current_e_s) if dark_current_map_e_s is None else np.asarray(dark_current_map_e_s)
        response = np.ones(shape) if photosensitivity_map is None else np.asarray(photosensitivity_map)
        if (dark.shape != shape or response.shape != shape or not np.isfinite(dark).all()
                or not np.isfinite(response).all() or np.any(dark < 0)
                or np.any((response < 0) | (response > 1))):
            raise ValueError('Detector maps need finite, nonnegative rates and responses in [0, 1]')
        if not shutter_open:
            # A closed shutter blocks photons, not dark generation or read noise.
            # No scene rendering is needed for this instrument calibration mode.
            electrons = self.detector_image(np.zeros(shape), dark, duration, time_s)
            empty = np.zeros(shape, bool)
            empty.setflags(write=False)
            self.last_linear_rgb = np.zeros((*shape, 3))
            return (ImageFrame(time_s, duration, electrons, (0, 0, cfg.width, cfg.image_height), False),
                    ImageTruth(time_s, 0., 0., 0., (np.nan, np.nan), empty,
                               epoch_s=time_s-duration/2))
        position, velocity = np.asarray(position, float), np.asarray(velocity, float)
        q_start = Rotation.from_matrix(rotation_matrix(q_wxyz) @ Rotation.from_rotvec(-np.asarray(angular_velocity)*duration).as_matrix()).as_quat()[[3, 0, 1, 2]]
        start = camera_pose(position-velocity*duration, q_start)
        end = camera_pose(position, q_wxyz)
        midpoint, epoch = interpolate_pose(start, end, .5), time_s-duration/2
        slot = int(round(time_s/cfg.sample_period_s))
        seed = int(np.random.SeedSequence([cfg.render_seed, slot]).generate_state(1)[0])
        # Every pass sees identical geometry and illumination within this shutter.
        # The scene remains local so the next frame cannot inherit stale spin,
        # albedo, Sun direction or geometry from this exposure.
        scene = self.build_scene(self.sensor_dict(start, end, duration), sun_direction, epoch)
        sensor = scene.sensors()[0]
        rgb = self.render_exposure(start, end, duration, sun_direction, epoch, seed=seed, scene=scene, sensor=sensor)
        occupancy = self.render_exposure(start, end, duration, sun_direction, epoch, seed=seed, coverage=True, scene=scene, sensor=sensor)[..., 0]
        mask, depth, normals = self.geometry(midpoint, sun_direction, epoch, scene=scene)
        # Neutral RGB is a band-integrated research radiance. Albedo and solar
        # irradiance already enter the BSDF/emitter; do not multiply them again.
        expected = rgb.mean(axis=2)*cfg.radiance_to_electrons_per_s*duration
        sigma = max(cfg.psf_sigma_pixels, .42*cfg.wavelength_m*cfg.fx/cfg.aperture_m)
        expected = gaussian_filter(expected, sigma, mode='constant')
        live, readout = np.ones_like(mask), np.zeros_like(mask)
        window = window or (0, 0, cfg.width, cfg.image_height)
        for rectangle in (window, dead_region):
            if rectangle is None:
                continue
            x0, y0, x1, y1 = rectangle
            if (any(not isinstance(x, (int, np.integer)) for x in rectangle)
                    or not 0 <= x0 < x1 <= cfg.width or not 0 <= y0 < y1 <= cfg.image_height):
                raise ValueError('Readout and defect rectangles must be inside the detector')
        x0, y0, x1, y1 = window
        readout[y0:y1, x0:x1] = True
        if dead_region is not None:
            x0, y0, x1, y1 = dead_region
            live[y0:y1, x0:x1] = False
        # Sensitivity changes photon collection before shot noise. Dark current
        # is independent: painting a black output rectangle would erase it.
        illuminated = expected > cfg.read_noise_e**2
        expected *= live*response
        electrons = self.detector_image(expected, dark, duration, time_s)*readout
        target = occupancy > .01
        snr = float(np.mean(expected[target]/np.sqrt(expected[target]+dark[target]*duration+cfg.read_noise_e**2+1e-20))) if target.any() else 0.
        saturation = float(np.mean(electrons[target] >= .98*cfg.full_well_e)) if target.any() else 0.
        world_vertices = self.vertices @ self.asteroid_rotation(epoch).T
        track = np.stack([self._project(world_vertices, interpolate_pose(start, end, u)) for u in np.linspace(0, 1, 9)])
        projected = track.reshape(-1, 2)
        partial = bool(target.any() and np.any((projected[:, 0] < -.5) | (projected[:, 0] > cfg.width-.5)
                                               | (projected[:, 1] < -.5) | (projected[:, 1] > cfg.image_height-.5)))
        # Readout, defects and off-frame loss all use shutter-averaged geometry.
        # Midpoint depth is never averaged into a fictitious moving surface.
        coverage = float(np.sum(occupancy*live*response*readout)/max(np.sum(occupancy), 1e-20))
        if partial:
            coverage *= self._frame_fraction(start, end, duration, sun_direction, epoch, projected, occupancy, scene=scene)
        span = np.linalg.norm(track[-1]-track[0], axis=1)
        smear = float(np.nanmean(span)) if np.isfinite(span).any() else 0.
        center = tuple(self._project(np.zeros((1, 3)), midpoint)[0])
        for array in (electrons, rgb, occupancy, mask, depth, normals, live, illuminated):
            array.setflags(write=False)
        self.last_linear_rgb = rgb
        truth = ImageTruth(time_s, coverage, smear, snr, center, mask, saturation,
                           photoresponsive=live, illuminated=illuminated, occupancy=occupancy,
                           depth_m=depth, normals_i=normals, epoch_s=epoch, partially_visible=partial)
        return ImageFrame(time_s, duration, electrons, tuple(window)), truth

    def detector_image(self, photoelectrons, dark_rate, duration, time_s):
        """Integrate electron generation before Poisson/read noise and clipping.

        Dark-current physics follows Becker et al., JPL Publication 08-22,
        https://nepp.nasa.gov/files/16411/08_164_3_JPL_Becker.pdf. Instrument
        constants and local patches are research assumptions, not flight fits.
        """
        cfg = self.config
        slot = int(round(time_s/cfg.sample_period_s))
        rng = np.random.default_rng(np.random.SeedSequence([cfg.rng_seed, slot]))
        electrons = np.asarray(photoelectrons) + np.asarray(dark_rate)*duration
        if cfg.detector_noise:
            electrons = rng.poisson(np.maximum(electrons, 0)).astype(float) + rng.normal(0., cfg.read_noise_e, electrons.shape)
        electrons = np.clip(electrons, 0., cfg.full_well_e)
        electrons.setflags(write=False)
        return electrons

    def _frame_fraction(self, start, end, duration, sun_direction, epoch, projected, occupancy, *, scene=None):
        """Measure expanded-film occupancy against the same exposure geometry."""
        cfg = self.config
        finite = projected[np.all(np.isfinite(projected), axis=1)]
        if not len(finite):
            return 0.
        lo = np.floor(np.minimum(finite.min(axis=0), [0, 0])).astype(int)-2
        hi = np.ceil(np.maximum(finite.max(axis=0), [cfg.width, cfg.image_height])).astype(int)+2
        size = hi-lo
        if np.prod(size) > 16_000_000:
            # A surface-intersecting or extreme close-up camera is outside the
            # bounded approach study; do not fabricate a complete silhouette.
            raise ValueError('Projected body exceeds the supported 16-million-pixel truth film')
        principal = np.asarray(cfg.center_pixels)-lo
        sensor = self.mi.load_dict(self.sensor_dict(start, end, duration, width=int(size[0]), height=int(size[1]), principal=principal))
        if scene is None:
            scene = self.build_scene(sensor, sun_direction, epoch)
        full = np.asarray(self.mi.render(scene, sensor=sensor, integrator=self._coverage_integrator,
                                         spp=4, seed=cfg.render_seed))[..., 0].sum()
        return float(np.clip(occupancy.sum()/max(full, 1.), 0., 1.))


@dataclass
class CameraInputs:
    """Exposure-end inertial state, Sun direction and commanded acquisition."""
    position: InputPort[np.ndarray] = input_port(np.ndarray)
    velocity: InputPort[np.ndarray] = input_port(np.ndarray)
    q: InputPort[np.ndarray] = input_port(np.ndarray)
    w: InputPort[np.ndarray] = input_port(np.ndarray)
    sun_direction_i: InputPort[np.ndarray] = input_port(np.ndarray)
    exposure_s: InputPort[float] = input_port(float)
    window: InputPort[tuple] = input_port(tuple)
    acquire: InputPort[bool] = input_port(bool)
    shutter_open: InputPort[bool] = input_port(bool)


@dataclass
class CameraOutputs:
    """Measured frame plus explicitly separate display and evaluation products."""
    frame: OutputPort[ImageFrame] = output_port(ImageFrame)
    truth: OutputPort[ImageTruth] = output_port(ImageTruth)
    image: OutputPort[np.ndarray | None] = output_port(np.ndarray | None)
    asteroid_mask: OutputPort[np.ndarray] = output_port(np.ndarray)
    asteroid_visible: OutputPort[bool] = output_port(bool)


@dataclass
class CameraParameters:
    """Detector-local plant faults without disclosure to image processing."""
    dead_region: NodeParameter[tuple | None] = parameter(None, value_type=tuple | None)
    dark_current_map_e_s: NodeParameter[np.ndarray | None] = parameter(None, value_type=np.ndarray | None)
    photosensitivity_map: NodeParameter[np.ndarray | None] = parameter(None, value_type=np.ndarray | None)


class NodeAsteroidCamera(Node[CameraInputs, CameraOutputs, CameraParameters, CameraConfig]):
    """Adapt syssim state ports to the canonical Mitsuba camera."""
    Inputs, Outputs, Parameters, Config = CameraInputs, CameraOutputs, CameraParameters, CameraConfig

    def __init__(self, asteroid='Eros', config=None, *, renderer=None, **kwargs):
        """Initialize the renderer at the configured acquisition cadence."""
        cfg = config or CameraConfig()
        kwargs.setdefault('sample_period', cfg.sample_period_s)
        super().__init__(config=cfg, **kwargs)
        self.camera = renderer if renderer is not None else MitsubaCamera(asteroid, cfg)
        if self.camera.config is not cfg:
            raise ValueError('A supplied renderer must share the node camera configuration')

    def update(self, sim_time):
        """Publish fresh measurements and derive display pixels from that frame."""
        if self.i.acquire.read().value is False:
            return
        values = [getattr(self.i, key).read().value for key in ('position', 'q', 'velocity', 'w', 'sun_direction_i')]
        if any(value is None for value in values):
            return
        frame, truth = self.camera.expose(*[to_numpy(v) for v in values], time_s=float(sim_time),
                                        exposure_s=self.i.exposure_s.read().value,
                                        dead_region=self.p.dead_region.value, window=self.i.window.read().value,
                                        shutter_open=self.i.shutter_open.read().value is not False,
                                        dark_current_map_e_s=self.p.dark_current_map_e_s.value,
                                        photosensitivity_map=self.p.photosensitivity_map.value)
        self.o.frame.write(frame, sim_time)
        self.o.truth.write(truth, sim_time)
        # Output-port faults act on the same measurement consumed by OpNav.
        measured = self.o.frame.read().value
        display = np.clip(measured.image_e/self.config.full_well_e, 0., 1.)**(1/2.2)
        self.o.image.write(np.repeat((255*display).astype(np.uint8)[..., None], 3, axis=2), sim_time)
        self.o.asteroid_mask.write(truth.mask.astype(np.uint8)*255, sim_time)
        self.o.asteroid_visible.write(bool(truth.mask.any()), sim_time)
