"""Low-speed numerical stability, convergence, and shared-observer parity."""


import numpy as np
import pytest
from asteroid_flyby_syssim.nodes.rwa.reaction_wheel import ReactionWheelConfig
from asteroid_flyby_syssim.nodes.rwa.wheel_dynamics import implicit_wheel_speed
from scipy.integrate import solve_ivp


@pytest.mark.parametrize("scale", [1.0, 8.0, 12.0])
@pytest.mark.parametrize("initial", [-10.0, -0.1, -0.001, 0.001, 0.1, 10.0])
def test_unpowered_friction_cannot_grow_energy_or_reverse_rotor(scale, initial):
    cfg = ReactionWheelConfig()
    inertia, viscous, coulomb = (
        cfg.wheel_inertia_kgm2[0],
        cfg.viscous_friction_nms * scale,
        cfg.coulomb_friction_nm * scale,
    )
    for dt in (0.1, 0.5, 2.0):
        speed = initial
        for _ in range(100):
            next_speed = implicit_wheel_speed(speed, 0.0, dt, inertia, viscous, coulomb)
            assert 0 <= next_speed * speed and abs(next_speed) <= abs(speed) + 1e-15
            speed = next_speed


@pytest.mark.parametrize("scale", [1.0, 8.0, 12.0])
def test_low_speed_converges_to_continuous_friction_without_chatter(scale):
    cfg = ReactionWheelConfig()
    j, b, c = (
        cfg.wheel_inertia_kgm2[0],
        cfg.viscous_friction_nms * scale,
        cfg.coulomb_friction_nm * scale,
    )
    reference = solve_ivp(
        lambda t, w: -(b * w + c * np.tanh(w / 0.01)) / j,
        (0.0, 1.0),
        [0.001],
        rtol=1e-11,
        atol=1e-14,
    ).y[0, -1]
    errors = []
    for dt in (0.5, 0.1):
        speed = 0.001
        for _ in range(round(1 / dt)):
            speed = implicit_wheel_speed(speed, 0.0, dt, j, b, c)
        errors.append(abs(speed - reference))
    assert errors[1] < errors[0] < 2.5e-4


def test_implicit_equation_residual_across_drive_and_friction_ranges():
    rng = np.random.default_rng(241)
    j = ReactionWheelConfig().wheel_inertia_kgm2[0]
    for _ in range(500):
        old, torque, scale, dt = (
            rng.uniform(-630.0, 630.0),
            rng.uniform(-0.12, 0.12),
            rng.uniform(0.0, 1000.0),
            rng.uniform(0.0, 10.0),
        )
        b, c = 1e-5 * scale, 2e-5 * scale
        speed = implicit_wheel_speed(old, torque, dt, j, b, c)
        residual = (
            speed - old - dt * (torque - b * speed - c * np.tanh(speed / 0.01)) / j
        )
        assert abs(residual) < 1e-9


def test_old_explicit_euler_chatter_is_reproduced_as_a_regression_control():
    j = ReactionWheelConfig().wheel_inertia_kgm2[0]
    for scale in (8.0, 12.0):
        old, corrected = 0.001, 0.001
        trace = []
        for _ in range(40):
            old -= 0.5 * scale * (1e-5 * old + 2e-5 * np.tanh(old / 0.01)) / j
            corrected = implicit_wheel_speed(
                corrected, 0.0, 0.5, j, scale * 1e-5, scale * 2e-5
            )
            trace.append(old)
        assert np.sqrt(np.mean(np.square(trace[-10:]))) > 0.009
        assert abs(corrected) < 1e-9
