"""Stable scalar integration of the existing smooth wheel-friction law.

Backward Euler is applied to J*w' = torque - b*w - c*tanh(w/0.01).
The implicit equation is strictly monotone and odd about its driven target.
For zero drive, the root has the old speed's sign and no greater magnitude:
rotor kinetic energy cannot increase, for any positive step. This removes the
explicit-Euler low-speed instability without changing friction coefficients.
Energy-dissipative implicit integration: Hairer and Lubich (2013 preprint),
https://www.unige.ch/~hairer/preprints/gradientflow.pdf. The scalar solve below
is our specialization, not a reproduction of their general-purpose methods.
"""

from math import copysign, expm1, isfinite, tanh


def motor_lag_step(command, previous, dt, time_constant, *, enabled=True):
    """Exact endpoint and mean torque for tau*T' = command - T (held command).

    The angular impulse is dt*mean, not dt*endpoint. This elementary analytic
    integral is shared by plant and nominal model with their independent
    parameters; it introduces no fitted relation. A disabled drive removes
    electromagnetic torque immediately; zero lag is an ideal torque source.
    """
    if (not all(isfinite(x) for x in (command, previous, dt, time_constant))
            or dt < 0 or time_constant < 0):
        raise ValueError('Finite torque and nonnegative step/lag required')
    if not enabled:
        return 0., 0.
    if dt == 0:
        return previous, previous
    if time_constant == 0:
        return command, command
    ratio = dt/time_constant
    if ratio == 0:  # Subnormal ratio: the representable limit is unchanged torque.
        return previous, previous
    fraction = -expm1(-ratio)
    return (previous + (command-previous)*fraction,
            command + (previous-command)*fraction/ratio)


def implicit_wheel_speed(speed, torque, dt, inertia, viscous, coulomb):
    """Return one backward-Euler step; motor torque is held over this slice.

    The positive root lies in [max((y-b)/(1+a),0), y/(1+a)]. Newton iteration
    starts at the lower bound; safeguarded bisection gives a bounded fallback.
    Keeping this scalar CPU solve shared avoids plant/nominal numerical mismatch.
    """
    if (
        not all(isfinite(x) for x in (speed, torque, dt, inertia, viscous, coulomb))
        or dt < 0
        or inertia <= 0
        or viscous < 0
        or coulomb < 0
    ):
        raise ValueError(
            "Finite wheel inputs, positive inertia, and nonnegative friction/step required"
        )
    a, b = dt * viscous / inertia, dt * coulomb / inertia
    target = speed + dt * torque / inertia
    y = abs(target)
    lower, upper = max((y - b) / (1 + a), 0.0), y / (1 + a)
    value = lower
    for _ in range(40):
        friction = tanh(value / 0.01)
        residual = (1 + a) * value + b * friction - y
        if abs(residual) <= 1e-13 * (1 + y):
            return copysign(value, target)
        if residual < 0:
            lower = value
        else:
            upper = value
        candidate = value - residual / (1 + a + b * (1 - friction * friction) / 0.01)
        value = candidate if lower < candidate < upper else 0.5 * (lower + upper)
    raise ArithmeticError("Implicit wheel-friction solve did not converge")
