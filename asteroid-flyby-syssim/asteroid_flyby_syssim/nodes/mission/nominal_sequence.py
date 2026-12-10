"""Nominal flyby sequence, using onboard estimated true anomaly (nu).

Default phases before navigation margins (boundaries in MissionPhaseConfig):
* Approach, nu < -45 deg: Sun-pointing cruise, payload standby, battery charging.
* Pre-encounter, -45 <= nu < -10 deg: coarse acquisition, then fine tracking;
  check settled pointing, battery reserve, wheel momentum and temperature.
* Encounter science, -10 <= nu < +10 deg: maintain asteroid tracking; enable
  science only with settled pointing and adequate measured resource margins.
* Post-encounter, +10 <= nu < +45 deg: payload off, return smoothly to the Sun,
  recharge and reduce wheel heating.
* Downlink/cruise, nu >= +45 deg: sustain low-load Sun pointing. Actual downlink
  awaits an antenna/Earth-pointing model; this phase does not claim data return.

Phase comes from propagated ground navigation, not trajectory truth. Scheduling
uses a three-sigma navigation guard: begin acquisition/science early and end
science/return late enough to cover estimated anomaly uncertainty. Readiness
uses measured housekeeping and estimated attitude relative to the fine command.
The router bounds slew rate; the allocator continuously balances wheel momentum.
This nominal schedule provides no fault diagnosis or latched recovery policy.
The operational pattern follows NASA's encounter/near-encounter/far-encounter
description: https://science.nasa.gov/learn/basics-of-space-flight/chapter16-1/
"""

from dataclasses import dataclass

import numpy as np
from syssim.core import EmptySpec, InputPort, Node, OutputPort, input_port, output_port

from ..common import quat_apply_wxyz, to_bool, to_float, to_numpy
from .mission_phase import MISSION_PHASE_IDS, MissionContextEstimate, MissionPhaseConfig


@dataclass
class NominalSequenceConfig:
    navigation_sigma_margin: float = 3.0
    settling_time_s: float = 10.0
    pointing_tolerance_deg: float = 0.5
    rate_error_tolerance_deg_s: float = 0.1
    maximum_momentum_fraction: float = 0.8
    temperature_margin_c: float = 10.0
    # Conservative encounter + Sun-return allowance; energy budget assumes
    # zero generation and continuous maximum wheel electrical demand.
    resource_reserve_duration_s: float = 3600.0
    maximum_telemetry_age_s: float = 2.0
    maximum_slew_rate_deg_s: float = 0.2


@dataclass
class NodeNominalSequenceInputs:
    context: InputPort[MissionContextEstimate] = input_port(MissionContextEstimate)
    q_est: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(4,))
    w_est: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    fine_q_cmd: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(4,))
    fine_w_cmd: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    fine_acquired: InputPort[bool] = input_port(bool)
    state_of_charge: InputPort[float] = input_port(float)
    eps_valid: InputPort[bool] = input_port(bool)
    eps_sample_time_s: InputPort[float] = input_port(float)
    wheel_speed_0: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(1,)
    )
    wheel_speed_1: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(1,)
    )
    wheel_speed_2: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(1,)
    )
    wheel_speed_3: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(1,)
    )
    wheel_temperature_0: InputPort[float] = input_port(float)
    wheel_temperature_1: InputPort[float] = input_port(float)
    wheel_temperature_2: InputPort[float] = input_port(float)
    wheel_temperature_3: InputPort[float] = input_port(float)
    feedback_valid: InputPort[bool] = input_port(bool)
    speed_margin_rad_s: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(4,))


@dataclass
class NodeNominalSequenceOutputs:
    phase_id: OutputPort[int] = output_port(int)
    mode: OutputPort[str] = output_port(str)
    payload_enabled: OutputPort[bool] = output_port(bool)
    load_shed: OutputPort[bool] = output_port(bool)
    encounter_ready: OutputPort[bool] = output_port(bool)


class NodeNominalSequence(
    Node[
        NodeNominalSequenceInputs,
        NodeNominalSequenceOutputs,
        EmptySpec,
        NominalSequenceConfig,
    ]
):
    """Produce nominal behavior commands for the recovery override boundary."""

    Inputs = NodeNominalSequenceInputs
    Outputs = NodeNominalSequenceOutputs
    Config = NominalSequenceConfig

    def __init__(
        self,
        *,
        resource_config,
        wheel_config,
        thermal_config,
        phase_config=None,
        config=None,
        **kwargs,
    ):
        super().__init__(config=config, **kwargs)
        self._phases = phase_config or MissionPhaseConfig()
        wheel_speed_limit = min(
            wheel_config.wheel_speed_max_rads[0],
            wheel_config.momentum_max_nms[0] / wheel_config.wheel_inertia_kgm2[0],
        )
        self._speed_limit = wheel_speed_limit
        self._temperature_limit = (
            thermal_config.maximum_temperature_c - self.config.temperature_margin_c
        )
        current_max = (
            wheel_config.torque_max_nm[0] / thermal_config.torque_constant_nm_per_a
        )
        maximum_power = resource_config.nominal_load_w + 4 * (
            thermal_config.electronics_idle_power_w
            + current_max**2 * thermal_config.winding_resistance_ohm
            + wheel_config.torque_max_nm[0] * wheel_speed_limit
        )
        self.minimum_science_soc = resource_config.minimum_survival_soc + (
            maximum_power
            * self.config.resource_reserve_duration_s
            / (3600 * resource_config.battery_capacity_wh)
        )

    def depends(self):
        # Fine guidance consumes our enable command through the recovery manager.
        # Its previous sample supplies readiness, breaking that feedback cycle.
        return list(
            dict.fromkeys(
                port.source.node
                for port in self.iter_input_ports()
                if port.source is not None and not port.attr_name.startswith("fine_")
            )
        )

    def initialize(self):
        self._settled_since = None
        self._phase_id = -1
        self._write(0.0, "sun_cruise", False, False)

    def update(self, sim_time):
        context = self.i.context.read().value
        if (
            context is None
            or not context.valid
            or not 0 <= sim_time - context.time <= self.config.maximum_telemetry_age_s
        ):
            self._settled_since = None
            self._write(sim_time, "sun_cruise", False, False)
            return
        # A single flyby only moves forward; a new navigation solution must not
        # restart a completed science phase.
        margin = self.config.navigation_sigma_margin * context.true_anomaly_std_deg
        boundaries = (
            self._phases.pre_encounter_start_deg - margin,
            self._phases.science_start_deg - margin,
            self._phases.science_end_deg + margin,
            self._phases.post_encounter_end_deg + margin,
        )
        phase_id = sum(context.true_anomaly_deg >= boundary for boundary in boundaries)
        self._phase_id = max(self._phase_id, phase_id)
        track = self._phase_id in (
            MISSION_PHASE_IDS["pre_encounter"],
            MISSION_PHASE_IDS["encounter_science"],
        )
        settled = track and self._pointing_settled(sim_time)
        self._settled_since = (
            (sim_time if self._settled_since is None else self._settled_since)
            if settled
            else None
        )
        ready = bool(
            self._settled_since is not None
            and sim_time - self._settled_since >= self.config.settling_time_s
            and self._resources_ready(sim_time)
        )
        science = self._phase_id == MISSION_PHASE_IDS["encounter_science"] and ready
        self._write(sim_time, "fine_track" if track else "sun_cruise", science, ready)

    def _pointing_settled(self, sim_time):
        ports = (
            self.i.q_est,
            self.i.w_est,
            self.i.fine_q_cmd,
            self.i.fine_w_cmd,
            self.i.fine_acquired,
        )
        if not all(self._fresh(port, sim_time) for port in ports):
            return False
        if not to_bool(self.i.fine_acquired.read().value):
            return False
        look = to_numpy(quat_apply_wxyz(self.i.q_est.read().value, [1.0, 0.0, 0.0]))
        goal = to_numpy(
            quat_apply_wxyz(self.i.fine_q_cmd.read().value, [1.0, 0.0, 0.0])
        )
        error_deg = np.rad2deg(np.arccos(np.clip(look @ goal, -1.0, 1.0)))
        rate_error = np.linalg.norm(
            to_numpy(self.i.w_est.read().value)
            - to_numpy(self.i.fine_w_cmd.read().value)
        )
        return (
            error_deg <= self.config.pointing_tolerance_deg
            and np.rad2deg(rate_error) <= self.config.rate_error_tolerance_deg_s
        )

    def _fresh(self, port, sim_time):
        sample = port.read()
        return (
            sample.value is not None
            and np.all(np.isfinite(to_numpy(sample.value)))
            and 0 <= sim_time - sample.time <= self.config.maximum_telemetry_age_s
        )

    def _resources_ready(self, sim_time):
        feedback = self.i.feedback_valid.read().value
        if feedback is not None and (not self._fresh(self.i.feedback_valid, sim_time)
                                     or not to_bool(feedback)):
            return False
        margin = self.i.speed_margin_rad_s.read().value
        if margin is not None and not self._fresh(self.i.speed_margin_rad_s, sim_time):
            return False
        margin = np.zeros(4) if margin is None else to_numpy(margin)
        if not all(
            self._fresh(port, sim_time)
            for port in (
                self.i.state_of_charge,
                self.i.eps_valid,
                self.i.eps_sample_time_s,
            )
        ):
            return False
        if (
            not to_bool(self.i.eps_valid.read().value)
            or not 0
            <= sim_time - to_float(self.i.eps_sample_time_s.read().value)
            <= self.config.maximum_telemetry_age_s
            or to_float(self.i.state_of_charge.read().value) < self.minimum_science_soc
        ):
            return False
        for index in range(4):
            speed = getattr(self.i, f"wheel_speed_{index}")
            temperature = getattr(self.i, f"wheel_temperature_{index}")
            if not self._fresh(speed, sim_time) or not self._fresh(
                temperature, sim_time
            ):
                return False
            if (
                abs(float(to_numpy(speed.read().value).reshape(-1)[0]))
                + margin[index]
                > self._speed_limit * self.config.maximum_momentum_fraction
                or to_float(temperature.read().value) > self._temperature_limit
            ):
                return False
        return True

    def _write(self, sim_time, mode, payload, ready):
        self.o.phase_id.write(self._phase_id, sim_time)
        self.o.mode.write(mode, sim_time)
        self.o.payload_enabled.write(bool(payload), sim_time)
        self.o.load_shed.write(mode == "sun_cruise", sim_time)
        self.o.encounter_ready.write(bool(ready), sim_time)
