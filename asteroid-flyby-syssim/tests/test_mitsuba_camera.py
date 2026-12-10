"""Physical imaging checks and small analytic fixtures for guidance tests."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from asteroid_flyby_syssim.nodes.imaging.assets import ShapeAsset, load_shape, mesh_normals, surface_albedo
from asteroid_flyby_syssim.nodes.imaging.camera import CameraConfig, MitsubaCamera, camera_pose
from asteroid_flyby_syssim.nodes.imaging.measurement import ImageFrame
from asteroid_flyby_syssim.nodes.imaging.opnav import ClassicalOpNav, lambert_centroid_fraction


def sphere(config=None):
    """Build an analytic test mesh; research datasets use the named bodies."""
    z = np.linspace(1., -1., 1500)
    a = np.arange(len(z))*np.pi*(3-np.sqrt(5))
    r = np.sqrt(1-z*z)
    vertices = np.column_stack((r*np.cos(a), r*np.sin(a), z))*1000
    v, f, n = mesh_normals(vertices, ConvexHull(vertices).simplices, True)
    cfg = config or CameraConfig(width=128, fov_deg=2., solar_band_irradiance_w_m2=1., starfield=False, spp=32)
    return MitsubaCamera(config=cfg, asset=ShapeAsset(v, f, n, {'body': 'analytic-test-sphere'}))


def expose(camera, **kwargs):
    """Acquire a test sphere from exposure-end state with known illumination."""
    inputs = dict(position=np.array([-100000., 0., 0.]), q_wxyz=np.array([1., 0., 0., 0.]),
                  velocity=np.zeros(3), angular_velocity=np.zeros(3),
                  sun_direction=np.array([-1., 0., 0.]), time_s=2.)
    inputs.update(kwargs)
    return camera.expose(**inputs)


def test_projection_roll_and_rectangular_principal_point():
    """Published detector axes agree with syssim despite Mitsuba's image axes."""
    cfg = CameraConfig(width=96, height=64, fov_deg=2., principal_point=(43., 27.),
                       starfield=False, detector_noise=False, solar_band_irradiance_w_m2=.1)
    camera = sphere(cfg)
    frame, truth = expose(camera, position=np.array([-100000., -300., 0.]))
    result = ClassicalOpNav(cfg).process(frame, [1, 0, 0, 0], [0, 0, 0], [-1, 0, 0])
    assert frame.image_e.shape == (64, 96)
    assert truth.center_pixels[0] > cfg.center_pixels[0]+5
    assert np.linalg.norm(np.asarray(result.centroid_pixels)-truth.center_pixels) < .4
    q = Rotation.from_rotvec([np.pi/2, 0, 0]).as_quat()[[3, 0, 1, 2]]
    _, rolled = expose(camera, position=np.array([-100000., -300., 0.]), q_wxyz=q)
    assert rolled.center_pixels[1] > cfg.center_pixels[1]+5


def test_measurement_boundary_and_repeatability():
    """Published pixels are reproducible, immutable and separate from truth."""
    camera = sphere()
    frame, truth = expose(camera)
    repeated, _ = expose(camera)
    np.testing.assert_array_equal(frame.image_e, repeated.image_e)
    assert set(ImageFrame.__dataclass_fields__) == {'time_s', 'exposure_s', 'image_e', 'window', 'shutter_open'}
    assert not frame.image_e.flags.writeable and not truth.mask.flags.writeable
    result = ClassicalOpNav(camera.config).process(frame, [1, 0, 0, 0], [0, 0, 0], [-1, 0, 0])
    assert not hasattr(ClassicalOpNav(camera.config).sensor, 'shape_model_path')
    assert result.valid and np.linalg.norm(np.asarray(result.centroid_pixels)-truth.center_pixels) < .4
    assert truth.motion_contrast_retention is None


def test_exposure_scaling_is_applied_once_before_detector_noise():
    """A stationary unsaturated scene integrates linearly with shutter time."""
    camera = sphere(CameraConfig(width=96, fov_deg=2., starfield=False, detector_noise=False,
                                 solar_band_irradiance_w_m2=.01, dark_current_e_s=0.))
    short, _ = expose(camera, exposure_s=.01)
    long, _ = expose(camera, exposure_s=.02)
    np.testing.assert_allclose(long.image_e, 2*short.image_e, rtol=1e-6)


def test_opnav_midpoint_attitude_compensates_a_pure_camera_slew():
    """A blurred symmetric target retains its known inertial bearing."""
    cfg = CameraConfig(width=256, height=192, fov_deg=2., exposure_s=.005,
                       starfield=False, detector_noise=False, spp=128,
                       solar_band_irradiance_w_m2=1.)
    camera = sphere(cfg)
    rate = [0., 0., 8/cfg.fx/cfg.exposure_s]
    frame, truth = expose(camera, angular_velocity=rate)
    result = ClassicalOpNav(cfg).process(frame, [1, 0, 0, 0], rate, [-1, 0, 0])
    assert result.valid
    assert np.linalg.norm(np.asarray(result.centroid_pixels)-truth.center_pixels) < .1
    assert np.linalg.norm(np.asarray(result.bearing_i)-[1, 0, 0])*cfg.fx < .1


def test_mesh_mask_includes_unlit_body_and_depth_is_midpoint_only():
    """A dark asteroid still occludes the starfield and occupies detector rays."""
    camera = sphere()
    frame, truth = expose(camera, sun_direction=[1., 0., 0.])
    assert truth.mask.sum() > 100
    assert np.isfinite(truth.depth_m[truth.mask]).all()
    assert np.isnan(truth.depth_m[~truth.mask]).all()
    assert truth.epoch_s == frame.time_s-frame.exposure_s/2
    assert np.mean(frame.image_e[truth.mask]) < 10


def test_detector_defect_and_clipped_target_have_physical_effects():
    """Photoresponse defects and off-frame geometry reduce usable coverage."""
    camera = sphere()
    good, nominal = expose(camera)
    bad, damaged = expose(camera, dead_region=(55, 0, 73, 128))
    assert damaged.coverage < nominal.coverage
    assert bad.image_e[50:75, 55:73].mean() < good.image_e[50:75, 55:73].mean()/10
    _, partial = expose(camera, position=[-100000., -1400., 0.])
    assert partial.partially_visible and partial.coverage < .9


def test_body_rotation_changes_between_frames_and_preserves_geometry():
    """Spin reorients the model without modifying its body-fixed vertices."""
    camera = sphere(CameraConfig(width=32, starfield=False, spin_period_s=10., spin_axis_i=(1., 1., 2.)))
    vertices = camera.vertices.copy()
    r = camera.asteroid_rotation(2.)
    np.testing.assert_allclose(r, camera.asteroid_rotation(12.), atol=1e-12)
    np.testing.assert_allclose(r[:, 2], np.array([1., 1., 2.])/np.sqrt(6), atol=1e-12)
    surface_albedo(camera.vertices, .15, .8, 17)
    np.testing.assert_array_equal(camera.vertices, vertices)


def test_cached_sky_tracks_flux_and_asset_changes(tmp_path):
    """Emitter reuse must not retain stale illumination after a scene change."""
    camera = sphere(CameraConfig(width=32, fov_deg=2., starfield=False, spp=64,
                                 solar_band_irradiance_w_m2=0., star_flux_w_m2=1.))
    sky = tmp_path/'sky.exr'
    camera.mi.Bitmap(np.ones((8, 16, 3), np.float32)).write(str(sky))
    camera.sky_path = sky
    pose = camera_pose([-100000., 0., 0.], [1, 0, 0, 0])
    first = camera.render_sharp(pose, [-1, 0, 0])
    camera.config.star_flux_w_m2 = 2.
    second = camera.render_sharp(pose, [-1, 0, 0])
    np.testing.assert_allclose(second, 2*first, rtol=1e-5, atol=1e-6)
    # Replacing the same asset path must also invalidate the uploaded map.
    camera.mi.Bitmap(np.zeros((16, 32, 3), np.float32)).write(str(sky))
    dark = camera.render_sharp(pose, [-1, 0, 0])
    assert first.max() > 0 and dark.max() == 0


def test_cast_shadow_obeys_sun_visibility():
    """A foreground plate shadows a visible patch on a separate rear plate."""
    # Analytic geometry is a renderer test fixture, never a training body.
    vertices = np.array([[0, -2, -2], [0, -2, 2], [0, 2, 2], [0, 2, -2],
                         [-1, -.4, -.4], [-1, -.4, .4], [-1, .4, .4], [-1, .4, -.4]])
    v, f, n = mesh_normals(vertices, [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]])
    cfg = CameraConfig(width=64, fov_deg=40., starfield=False, scale_factor=1., max_depth=2, spp=128)
    camera = MitsubaCamera(config=cfg, asset=ShapeAsset(v, f, n, {}))
    pose = camera_pose([-8, 0, 0], [1, 0, 0, 0])
    image = camera.render_sharp(pose, [-1, 1, 0]).mean(axis=2)
    shadow, lit = camera._project(np.array([[0, -1, 0], [0, 1, 0]]), pose).round().astype(int)
    dark_signal = image[shadow[1]-1:shadow[1]+2, shadow[0]-1:shadow[0]+2].mean()
    lit_signal = image[lit[1]-1:lit[1]+2, lit[0]-1:lit[0]+2].mean()
    assert lit_signal > 0 and dark_signal < .01*lit_signal


def test_asset_formats_preserve_units_and_body_identity(tmp_path):
    """PDS, PLY and OBJ use the same body split and explicit SI geometry."""
    camera = sphere()
    vertices = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    tab = tmp_path/'triangle.tab'
    tab.write_text('3 1\n0 0 0\n1 0 0\n0 1 0\n0 1 2\n')
    obj = tmp_path/'triangle.obj'
    obj.write_text('v 0 0 0\nv 1000 0 0\nv 0 1000 0\nf 1 2 3\n')
    ply = tmp_path/'triangle.ply'
    ply.write_text('ply\nformat ascii 1.0\nelement vertex 3\nproperty float x\nproperty float y\nproperty float z\nelement face 1\nproperty list uchar int vertex_indices\nend_header\n0 0 0\n1000 0 0\n0 1000 0\n3 0 1 2\n')
    for path in (tab, obj, ply):
        asset = load_shape('Eros', path)
        np.testing.assert_allclose(asset.vertices, np.asarray(vertices)*1000)
        assert asset.metadata['split'] == 'test' and asset.metadata['source_sha256']
    indexed = tmp_path/'indexed.tab'
    indexed.write_text('3 1\n1 0 0 0\n2 1 0 0\n3 0 1 0\n1 1 2 3\n')
    asset = load_shape('Itokawa', indexed)
    np.testing.assert_allclose(asset.vertices, np.asarray(vertices)*1000)
    np.testing.assert_array_equal(asset.faces, [[0, 1, 2]])
    assert asset.metadata['body'] == 'Itokawa' and asset.metadata['split'] == 'unassigned'


@pytest.mark.parametrize('kwargs', [{'width': 0}, {'height': 0}, {'spp': 0}, {'spin_axis_i': (0, 0, 0)},
                                  {'spin_period_s': -1}, {'albedo': 2}, {'exposure_s': -1}])
def test_invalid_camera_settings(kwargs):
    """Reject malformed acquisition settings before constructing a renderer."""
    with pytest.raises(ValueError):
        CameraConfig(**kwargs)


def test_analytic_photocenter_correction_limits():
    """Keep the existing spherical phase correction as an independent control."""
    assert lambert_centroid_fraction(0.) == 0.
    assert np.isclose(lambert_centroid_fraction(np.pi/2), 3*np.pi/16)
