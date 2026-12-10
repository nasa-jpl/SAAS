"""Shared Eros optical scenario for the physical flyby CLI.

This is a research scenario, not a reconstruction of a flight mission.
The external PDS Thomas MSI plate mesh is required; never silently substitute a
sphere or another asteroid. Optical/radiometric model citations and limitations
are documented in nodes/imaging/camera.py.
"""

from dataclasses import fields, is_dataclass
import hashlib
from pathlib import Path

import numpy as np

from .flyby_sim import FlybyRunConfig, _hyperbolic_state_from_params
from .nodes.environment.gravity import NodeAsteroidGravity


EROS_SHAPE_PATH = ('/mnt/data1/saas-workdir/reports/nsp_vision_2026-09-08/'
                   'assets/pds_eros_thomas/eros_2001012_001708.tab')


def set_scene_seed(config, seed, prefix=''):
    """Independent, stable per-source streams shared by matched controllers.

    Key derivation uses the config path, not visitation order or Python's salted
    hash. Camera noise also uses its acquisition slot, independently of actions.
    The resulting seeds are saved in scenario_manifest.json for reproducibility.
    """
    if type(seed) is not int or seed < 0:
        raise ValueError('Scene seed must be a nonnegative integer')
    for item in fields(config):
        value, name = getattr(config, item.name), prefix+item.name
        if is_dataclass(value):
            set_scene_seed(value, seed, name+'.')
        elif item.name in ('rng_seed', 'random_seed', 'render_seed', 'surface_seed'):
            source = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], 'little')
            setattr(config, item.name, int(np.random.SeedSequence([seed, source]).generate_state(1)[0]))


def require_shape_asset(config):
    """Validate after CLI overrides, without downloading or changing the model."""
    path = config.optical.shape_model_path
    if path is None or not Path(path).is_file():
        raise FileNotFoundError(
            f'Eros optical scenario requires the PDS Thomas plate mesh: {path!r}. '
            'Restore eros_2001012_001708.tab or set --run.optical.shape-model-path '
            'to its local copy; see the package README. No shape fallback is used.')


def vision_config(duration_s=36000., start_anomaly_deg=-75., *, spin=True, seed=None):
    """Eros shape/gravity, 4000-km miss distance, 1-km/s asymptotic flyby.

    Encounter geometry and fixed narrow-band camera are research design choices,
    not a reconstruction of a flight mission. Ground uncertainty is 0.03deg
    (2.1km cross-track at closest approach), not the old 5deg coarse placeholder.
    Classical optical navigation and the nominal command sequence are the
    default; optional visualization remains disabled. ``spin=False`` is an
    explicit static-shape qualification control, not the nominal scenario.
    """
    cfg = FlybyRunConfig()
    cfg.sim.duration_s = duration_s
    cfg.asteroid.asteroid, cfg.asteroid.gravity_lmax = 'Eros', 8
    mu = float(NodeAsteroidGravity(asteroid='Eros', lmax=8)._gravity_model.gm)
    cfg.flyby.periapsis_radius_m = 4e6
    eccentricity = 1+cfg.flyby.periapsis_radius_m*1000.**2/mu
    cfg.flyby.external_angle_deg = float(np.rad2deg(np.arccos(-1/eccentricity)))
    cfg.flyby.true_anomaly0_deg = start_anomaly_deg
    cfg.ground_navigation.cross_track_sigma_deg = .03
    cfg.ground_navigation.radial_sigma_fraction = .001
    # Four equal tetrahedral bias speeds carry no net body angular momentum.
    # Bias avoids zero crossings and leaves >70% of individual momentum capacity.
    cfg.rwa.initial_speed_rad_s = cfg.rwa.nominal_speed_bias_rad_s = (160.,)*4
    cfg.rwa.momentum_balance_gain_s_inv = .1
    cfg.optical.shape_model_path = EROS_SHAPE_PATH
    if spin:
        # NAIF pck00011.tpc BODY2000433_PM: deg/day; pole/epoch are design choices.
        # https://naif.jpl.nasa.gov/pub/naif/generic_kernels/pck/pck00011.tpc
        cfg.optical.spin_period_s = 360*86400/1639.38864745
    cfg.safe_mode.sun_environment.solar_distance_au = cfg.optical.solar_distance_au
    peri, velocity = _hyperbolic_state_from_params(mu, cfg.flyby.periapsis_radius_m,
        cfg.flyby.external_angle_deg, 0., cfg.flyby.inbound_ra_deg,
        cfg.flyby.inbound_dec_deg, cfg.flyby.bplane_angle_deg)
    # Known inertial Sun vector: 40deg phase at closest approach.
    sun = np.cos(np.deg2rad(40))*peri/np.linalg.norm(peri) + np.sin(np.deg2rad(40))*velocity/np.linalg.norm(velocity)
    cfg.safe_mode.sun_environment.sun_direction_i = tuple(sun)
    if seed is not None:
        set_scene_seed(cfg, seed)
    return cfg
