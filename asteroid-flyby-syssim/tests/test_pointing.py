"""Fine guidance requires a received optical estimate, not a truth-noise target."""

import numpy as np

from asteroid_flyby_syssim.nodes.imaging.opnav import ClassicalOpNav, NodeOpticalPointing
from test_mitsuba_camera import expose, sphere


def pointing():
    node = NodeOpticalPointing(name="pointing")
    for name, value in {
        'q_est': [1., 0., 0., 0.], 'coarse_q_cmd': [1., 0., 0., 0.],
        'coarse_position': [-100000., 0., 0.], 'coarse_velocity': [0., 100., 0.],
        'sun_direction_i': [0., 0., 1.],
    }.items():
        getattr(node.i, name).write(np.array(value), 2.)
    return node


def test_matching_coarse_command_does_not_invent_fine_acquisition():
    node = pointing()
    node.update(2.)
    assert not node.o.fine_acquired.read().value
    assert node.o.mode.read().value == 'coarse'
    np.testing.assert_allclose(node.o.w_cmd.read().value, [0., 0., -.001])
    assert not {'truth_position', 'truth_velocity'} & set(node.Inputs.__dataclass_fields__)


def test_actual_image_estimate_handover_expires_and_standby_removes_tracking():
    camera = sphere()
    frame, _ = expose(camera)
    estimate = ClassicalOpNav(camera.config).process(
        frame, [1., 0., 0., 0.], np.zeros(3), [-1., 0., 0.])
    assert estimate.valid
    node = pointing()
    node.i.estimate.write(estimate, 2.)
    node.update(2.)
    assert node.o.fine_acquired.read().value and node.o.mode.read().value == 'fine'
    assert np.isfinite(node.o.q_cmd.read().value).all()
    node.update(estimate.time_s + node.config.maximum_age_s + .5)
    assert not node.o.fine_acquired.read().value
    assert node.o.mode.read().value == 'coarse'
    node.i.tracking_enabled.write(False, 10.)
    node.update(10.)
    assert node.o.mode.read().value == 'standby'
    np.testing.assert_allclose(node.o.q_cmd.read().value, [1., 0., 0., 0.])
