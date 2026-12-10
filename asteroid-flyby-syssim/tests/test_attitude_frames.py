import numpy as np

from asteroid_flyby_syssim.nodes.attitude.control import NodeAttitudeController
from asteroid_flyby_syssim.nodes.attitude.dynamics import NodeAttitudeDynamics
from asteroid_flyby_syssim.nodes.common import (
    center_pointing_quaternion_wxyz,
    error_quaternion_wxyz,
    to_numpy,
)
from scipy.spatial.transform import Rotation


def _wxyz_from_xyzw(q_xyzw: np.ndarray) -> np.ndarray:
    return np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]], dtype=float)


def test_wie_error_sign_restoring_for_positive_z_error():
    """If current attitude has +z error wrt command, error vector should be +z.

    This matches the Wie-style controller sign where tau ~ -Kp*q_err drives the
    state back toward command.
    """
    q_cmd_bi = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    q_bi = _wxyz_from_xyzw(Rotation.from_euler("z", 10.0, degrees=True).as_quat())

    q_err = error_quaternion_wxyz(q_bi_wxyz=q_bi, q_cmd_bi_wxyz=q_cmd_bi)[1:]

    assert q_err[2] > 0.0
    assert abs(q_err[0]) < 1e-12
    assert abs(q_err[1]) < 1e-12


def test_center_pointing_command_continuity_with_prev_attitude_reference():
    """Consecutive look commands should remain smooth across track progression."""
    prev_q = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

    positions = [
        np.array([2.0e6, 8.0e5, 6.0e5]),
        np.array([1.8e6, 7.0e5, 5.0e5]),
        np.array([1.6e6, 6.0e5, 4.0e5]),
        np.array([1.4e6, 5.0e5, 3.0e5]),
    ]
    velocities = [
        np.array([-200.0, -120.0, -80.0]),
        np.array([-210.0, -118.0, -76.0]),
        np.array([-220.0, -116.0, -72.0]),
        np.array([-230.0, -114.0, -68.0]),
    ]

    max_step_deg = 0.0
    prev_rot = Rotation.from_quat([prev_q[1], prev_q[2], prev_q[3], prev_q[0]])

    for r_i, v_i in zip(positions, velocities):
        q_cmd = center_pointing_quaternion_wxyz(
            position_sc_i_m=r_i,
            velocity_sc_i_mps=v_i,
            prev_q_cmd_bi_wxyz=prev_q,
        )
        rot = Rotation.from_quat([q_cmd[1], q_cmd[2], q_cmd[3], q_cmd[0]])
        step_deg = np.degrees((rot * prev_rot.inv()).magnitude())
        max_step_deg = max(max_step_deg, float(step_deg))

        prev_q = q_cmd
        prev_rot = rot

    # This threshold is intentionally loose; we just want to catch discontinuous flips.
    assert max_step_deg < 60.0


def test_error_quaternion_scalar_negative_for_long_way_rotation():
    """A >180 deg error should yield negative scalar, enabling shortest-path sign flip."""
    q_cmd_bi = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    q_bi = _wxyz_from_xyzw(Rotation.from_euler("z", 200.0, degrees=True).as_quat())

    q_err = error_quaternion_wxyz(q_bi_wxyz=q_bi, q_cmd_bi_wxyz=q_cmd_bi)

    assert q_err[0] < 0.0
    assert q_err[3] > 0.0


def test_controller_cancels_rigid_body_gyroscopic_coupling():
    inertia = np.array([70.0, 60.0, 45.0])
    rate = np.array([0.1, -0.2, 0.3])
    wheel_momentum = np.array([0.2, -0.1, 0.3])
    controller = NodeAttitudeController(
        kp=0.037,
        kd=1.2,
        ki=0.0,
        integral_limit=0.2,
        inertia_kgm2=tuple(inertia),
    )
    identity = np.array([1.0, 0.0, 0.0, 0.0])
    controller.initialize()
    controller.i.q.write(identity, 0.0)
    controller.i.q_cmd.write(identity, 0.0)
    controller.i.w.write(rate, 0.0)
    controller.i.w_cmd.write(rate, 0.0)
    controller.i.h_rw.write(wheel_momentum, 0.0)

    controller.update(0.0)

    expected = np.cross(rate, inertia * rate + wheel_momentum)
    assert np.allclose(to_numpy(controller.o.tau_cmd_body.read().value), expected)


def test_coarse_step_torque_free_attitude_propagation_remains_finite():
    inertia = np.array([70.0, 60.0, 45.0])
    initial_rate = np.array([-0.7, 0.6, 0.5])
    node = NodeAttitudeDynamics(
        inertia_kgm2=tuple(inertia),
        x0=np.concatenate(([1.0, 0.0, 0.0, 0.0], initial_rate)),
    )
    node.initialize()
    node.i.tau_body.write(np.zeros(3), 0.0)
    node.i.h_rw_body.write(np.zeros(3), 0.0)
    initial_energy = 0.5 * np.sum(inertia * initial_rate**2)

    for step in range(1, 501):
        node.update(2.0 * step)

    final_rate = to_numpy(node.o.w.read().value)
    final_energy = 0.5 * np.sum(inertia * final_rate**2)
    assert np.all(np.isfinite(final_rate))
    assert abs(final_energy / initial_energy - 1.0) < 2e-3
