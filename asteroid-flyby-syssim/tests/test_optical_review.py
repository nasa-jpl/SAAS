"""Independent regression checks from the optical geometry/timing review."""

import numpy as np

from asteroid_flyby_syssim.nodes.imaging.opnav import ClassicalOpNav, NodeOpticalPointing
from test_mitsuba_camera import sphere, expose


def test_roll_smear_is_nonzero_for_an_extended_target_on_boresight():
    camera = sphere()
    _, truth = expose(camera, angular_velocity=np.array([.2, 0., 0.]), exposure_s=.5)
    assert truth.smear_pixels > 1.


def test_coverage_tracks_exposed_footprint_not_unshifted_endpoint_mask():
    camera = sphere()
    _, centered = expose(camera)
    _, shifted = expose(camera, position=np.array([-100000., -1000., 0.]))
    assert centered.coverage > .99
    assert shifted.coverage < .95
    assert shifted.smear_pixels < 1e-10  # Constant displacement is not blur.


def test_midpoint_bearing_is_propagated_to_current_guidance_epoch():
    camera = sphere()
    frame, _ = expose(camera, velocity=np.array([0., 150., 0.]), exposure_s=.5)
    estimate = ClassicalOpNav(camera.config).process(
        frame, [1., 0., 0., 0.], np.zeros(3), [-1., 0., 0.])
    assert estimate.valid
    assert estimate.epoch_s == 1.75
    assert estimate.time_s == 2.
    node = NodeOpticalPointing()
    node.i.q_est.write(np.array([1., 0., 0., 0.]), 2.)
    node.i.coarse_q_cmd.write(np.array([1., 0., 0., 0.]), 2.)
    node.i.estimate.write(estimate, 2.)
    node.i.coarse_position.write(np.array([-100000., 0., 0.]), 2.)
    node.i.coarse_velocity.write(np.array([0., 150., 0.]), 2.)
    node.i.sun_direction_i.write(np.array([-1., 0., 1.]), 2.)
    node.update(2.)
    ray = np.asarray(node.o.look_dir_cmd.read().value)
    error_rad = np.arctan2(np.linalg.norm(ray[1:]), ray[0])
    # Residual includes real image noise/photocentre error; not 77arcsec epoch lag.
    assert error_rad < 1 / camera.config.focal_pixels


def test_feedforward_is_in_current_body_frame_during_roll_handover():
    node = NodeOpticalPointing()
    node.i.q_est.write(np.array([1., 0., 0., 0.]), 2.)
    node.i.coarse_q_cmd.write(np.array([np.sqrt(.5), np.sqrt(.5), 0., 0.]), 2.)
    node.i.coarse_position.write(np.array([-100000., 0., 0.]), 2.)
    node.i.coarse_velocity.write(np.array([0., 100., 0.]), 2.)
    node.update(2.)
    np.testing.assert_allclose(node.o.w_cmd.read().value, [0., 0., -.001], atol=1e-12)
