"""Ray-level contracts for the camera-only Mitsuba shutter plugin."""

import numpy as np
import pytest
import subprocess
import sys

from asteroid_flyby_syssim.nodes.imaging.camera import select_mitsuba
from asteroid_flyby_syssim.nodes.imaging.motion_sensor import register_sensors


@pytest.mark.parametrize('duration', [0., .3])
def test_static_sensor_matches_standard_projection_and_differentials(duration):
    """Identical control poses preserve the standard sensor's complete rays."""
    mi = select_mitsuba()
    register_sensors()
    pose = mi.ScalarTransform4f.translate([2., 3., 4.]) @ mi.ScalarTransform4f.rotate([0, 1, 0], 30.)
    settings = {'fov': 17., 'near_clip': .2, 'far_clip': 150.,
                'principal_point_offset_x': .07, 'principal_point_offset_y': -.09,
                'film': {'type': 'hdrfilm', 'width': 80, 'height': 48,
                         'crop_width': 60, 'crop_height': 32, 'crop_offset_x': 3, 'crop_offset_y': 5}}
    normal = mi.load_dict(dict(settings, type='perspective', to_world=pose))
    moving = mi.load_dict(dict(settings, type='moving_perspective', to_world_start=pose,
                               to_world_end=pose, shutter_open=2., shutter_open_time=duration))
    args = (mi.Float([2., 2.+duration/2, 2.+duration]), mi.Float(.4),
            mi.Point2f([.1, .5, .9], [.8, .5, .2]), mi.Point2f(.3))
    for method in ('sample_ray', 'sample_ray_differential'):
        expected, ew = getattr(normal, method)(*args)
        actual, aw = getattr(moving, method)(*args)
        attributes = ['o', 'd', 'time', 'maxt', 'wavelengths']
        if method.endswith('differential'):
            attributes += ['o_x', 'o_y', 'd_x', 'd_y']
        for name in attributes:
            np.testing.assert_allclose(np.array(getattr(actual, name)), np.array(getattr(expected, name)), atol=2e-6, rtol=2e-6)
        np.testing.assert_array_equal(np.array(aw), np.array(ew))


def test_shutter_time_controls_translation_and_rotation():
    """The integrator's time moves camera rays rather than blurring an image."""
    mi = select_mitsuba()
    register_sensors()
    start = mi.ScalarTransform4f()
    end = mi.ScalarTransform4f.translate([10., 0., 0.]) @ mi.ScalarTransform4f.rotate([0, 1, 0], 90.)
    sensor = mi.load_dict({'type': 'moving_perspective', 'shutter_open': 3., 'shutter_open_time': 2.,
                          'to_world_start': start, 'to_world_end': end, 'near_clip': .01})
    ray, _ = sensor.sample_ray(mi.Float([3., 4., 5.]), .5, mi.Point2f(.5), mi.Point2f(.5))
    np.testing.assert_allclose(np.array(ray.d).T, [[0, 0, 1], [np.sqrt(.5), 0, np.sqrt(.5)], [1, 0, 0]], atol=2e-6)
    np.testing.assert_allclose(np.array(ray.o).T-np.array(ray.d).T*.01, [[0, 0, 0], [5, 0, 0], [10, 0, 0]], atol=2e-6)


def test_xml_registration_and_invalid_trajectory():
    """XML and Python share the plugin, and scale cannot enter camera poses."""
    mi = select_mitsuba()
    register_sensors()
    sensor = mi.load_string('''<sensor type="moving_perspective" version="3.0.0">
      <float name="shutter_open" value="1"/><float name="shutter_open_time" value="0.2"/>
      <transform name="to_world_start"><translate x="1"/></transform>
      <transform name="to_world_end"><translate x="2"/></transform>
    </sensor>''')
    assert float(sensor.shutter_open_time()) == pytest.approx(.2, abs=1e-6)
    with pytest.raises(RuntimeError, match='rigid'):
        mi.load_dict({'type': 'moving_perspective', 'to_world_end': mi.ScalarTransform4f.scale(2.)})


def test_small_slew_preserves_rigid_rays_with_runtime_sample_times():
    """A narrow-field yaw must not introduce pitch through quaternion drift."""
    import drjit as dr
    from scipy.spatial.transform import Rotation
    from asteroid_flyby_syssim.nodes.imaging.camera import camera_pose

    mi = select_mitsuba()
    register_sensors()
    angle = .0011
    start = camera_pose([0, 0, 0], Rotation.from_rotvec([0, 0, -angle]).as_quat()[[3, 0, 1, 2]])
    end = camera_pose([0, 0, 0], [1, 0, 0, 0])
    sensor = mi.load_dict({'type': 'moving_perspective', 'shutter_open_time': .005,
                          'to_world_start': mi.ScalarTransform4f(start),
                          'to_world_end': mi.ScalarTransform4f(end)})
    # Runtime arithmetic exercises backend sine, rather than constant folding.
    u = dr.arange(mi.Float, 1000)/999
    ray, _ = sensor.sample_ray(u*.005, .5, mi.Point2f(.5), mi.Point2f(.5))
    yaw = (np.asarray(u)-1)*angle
    expected = np.column_stack((np.cos(yaw), np.sin(yaw), np.zeros(1000)))
    np.testing.assert_allclose(np.asarray(ray.d).T, expected, atol=5e-7)


def test_wavelength_samples_and_weights_are_preserved_in_spectral_mode():
    """Check nonempty spectral samples in a process with its own variant."""
    subprocess.run([sys.executable, '-B', '-c', '''
import numpy as np
import mitsuba as mi
mi.set_variant('llvm_ad_spectral')
from asteroid_flyby_syssim.nodes.imaging.motion_sensor import register_sensors
register_sensors()
normal = mi.load_dict({'type': 'perspective'})
moving = mi.load_dict({'type': 'moving_perspective', 'shutter_open_time': .2})
args = (mi.Float(.1), mi.Float([.1,.3,.8]), mi.Point2f(.5), mi.Point2f(.2))
for method in ('sample_ray', 'sample_ray_differential'):
    expected, ew = getattr(normal, method)(*args)
    actual, aw = getattr(moving, method)(*args)
    assert np.array(actual.wavelengths).size > 0
    np.testing.assert_array_equal(np.array(actual.wavelengths), np.array(expected.wavelengths))
    np.testing.assert_array_equal(np.array(aw), np.array(ew))
'''], check=True, capture_output=True, text=True)
