"""One-axis wheel pair with an accelerated, illustrative bearing-health state.

Thermal history and indirect friction evidence are motivated by McMahon et al.
(ESMATS 2017) and Alidadi & Rahimi (2023), doi:10.3390/s23031474. The constants
below describe a short research experiment, not hardware lifetime or Rosetta.

The optional speed-activated variant represents depleted lubricant supply that
becomes inadequate at higher rolling frequency. Motivation: Fischer et al. (2019),
doi:10.3390/lubricants7020019. Its activation law and speeds are experimental
surrogates, not a fit to that paper or a validated reaction-wheel bearing model.
"""

from dataclasses import dataclass

import numpy as np
from syssim.core import InputPort, Node, OutputPort, input_port, output_port, parameter


@dataclass
class PairInputs:
    """Motor torques in Nm, with leading episode/action axes and two wheels."""

    torque: InputPort[np.ndarray] = input_port(np.ndarray)


@dataclass
class PairOutputs:
    """End-of-interval physical state; these ports are simulator truth."""

    state: OutputPort[np.ndarray] = output_port(np.ndarray)


@dataclass
class PairParameters:
    """Faultable external heat in W and extra viscous friction in Nms."""

    heat: object = parameter(0., value_type=object)
    friction: object = parameter(0., value_type=object)


class NodeThermalWheelPair(Node):
    """Integrate a body and two rotors while conserving total angular momentum.

    State columns are angle, body rate, two inertial rotor momenta, two housing
    temperatures, two bearing temperatures, and two accumulated damage values.
    Relative rotor speed is h/J - body_rate. Motor drive removal leaves the
    rotor free to coast; its momentum is never reset. Heat and friction are held
    over each interval, and body rate is frozen only inside the drag update.
    """

    Inputs, Outputs, Parameters = PairInputs, PairOutputs, PairParameters
    body_inertia = 5.
    wheel_inertia = .003
    torque_limit = .12
    torque_constant = .04

    def __init__(self, batch_shape, *, ambient=20., bearing_lag=12., housing_lag=8.,
                 friction_scale=1., starvation_speed=None, starvation_width=8., **kwargs):
        """Broadcast episode parameters over the candidate-action and wheel axes."""
        super().__init__(**kwargs)
        self.batch_shape = tuple(batch_shape)
        self.ambient = np.broadcast_to(ambient, self.batch_shape)[..., None]
        self.bearing_lag = np.broadcast_to(bearing_lag, self.batch_shape)[..., None]
        self.housing_lag = np.broadcast_to(housing_lag, self.batch_shape)[..., None]
        self.friction_scale = np.broadcast_to(friction_scale, self.batch_shape)[..., None]
        self.starvation_speed = (None if starvation_speed is None else
                                 np.broadcast_to(starvation_speed, self.batch_shape)[..., None])
        self.starvation_width = starvation_width
        self.initialize()

    def initialize(self):
        """Reset the physical state and the interval clock for a repeatable run."""
        self.state = np.zeros((*self.batch_shape, 10))
        self.state[..., 4:8] = self.ambient
        self.last_time = 0.
        self.o.state.write(self.state.copy(), 0.)

    def wheel_speed(self):
        """Return rotor speed relative to the body, in rad/s."""
        return self.state[..., 2:4] / self.wheel_inertia - self.state[..., 1, None]

    def degradation_activation(self):
        """Expose latent damage through rolling speed, without consulting study time.

        Below the supply-limited regime the surviving film supports low-demand
        motion. Above it, a smooth bounded transition raises damage-related drag.
        Setting no starvation speed recovers the original persistent-drag study.
        """
        if self.starvation_speed is None:
            return 1.
        excess = np.maximum((np.abs(self.wheel_speed()) - self.starvation_speed) / self.starvation_width, 0.)
        return excess ** 2 / (1. + excess ** 2)

    def update(self, sim_time):
        """Advance the held torque and fault inputs to the supplied interval end."""
        dt = sim_time - self.last_time
        s = self.state
        torque = np.clip(self.i.torque.read().value, -self.torque_limit, self.torque_limit)
        b = 1.e-5 * self.friction_scale * np.exp(-.02 * (s[..., 6:8] - 20.))
        b = b * (1. + 300. * s[..., 8:10] * self.degradation_activation()) + self.p.friction.value
        # Exact held-coefficient rotor update avoids stiffness as friction grows.
        gain = -np.expm1(-b * dt / self.wheel_inertia)
        dh = gain * (self.wheel_inertia * (torque / b + s[..., 1, None]) - s[..., 2:4])
        old_rate = s[..., 1].copy()
        s[..., 2:4] += dh
        s[..., 1] -= dh.sum(axis=-1) / self.body_inertia
        s[..., 0] += .5 * (old_rate + s[..., 1]) * dt
        # Housing cools rapidly; the unmeasured bearing lags and damage persists.
        old_housing = s[..., 4:6].copy()
        s[..., 4:6] += dt * ((self.ambient - old_housing) / self.housing_lag + self.p.heat.value / 8.)
        s[..., 6:8] += dt * (old_housing - s[..., 6:8]) / self.bearing_lag
        exposure = .02 * np.maximum(s[..., 6:8] - 45., 0.)
        s[..., 8:10] = 1. - (1. - s[..., 8:10]) * np.exp(-exposure * dt)
        self.last_time = sim_time
        self.o.state.write(s.copy(), sim_time)
