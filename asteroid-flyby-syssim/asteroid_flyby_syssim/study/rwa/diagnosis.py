"""Canonical model-based diagnosis using constraint suspension for the RWA study.

The nominal wheel constraint approximates bearing temperature with measured
housing temperature. Exhaustively modeling bearing-fluid temperature and its
persistent degradation is deliberately outside this initial model's scope.
An A+ extension could add a thermal observer and degradation state, motivated by
Alidadi & Rahimi (2023); it is future work, with no A+ implementation or evaluation.
This is a modeling-effort premise, not a universal limitation of physical models.

Suspension search is entirely syssim's DiagnosisSystem, inspired by MARPLE:
Fesq, Stephan & McNamee (1992), https://doi.org/10.4271/929105. The stateless
interval constraints avoid speculative observer-state updates. Sensors and known
commands are trusted nonsuspendable bindings; sensor faults are outside v1.
"""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from syssim.core import InputPort, Node, OutputPort, input_port, output_port
from syssim.diagnosis import DiagnosisStatus, DiagnosisSystem, NumericResidual

from .logic import CONSISTENT, ISOLATED, UNRESOLVED, TemporalMonitor


@dataclass
class BalanceInputs:
    """Interval source and observed context, all stamped at the interval end."""

    source: InputPort[float] = input_port(float)
    context: InputPort[np.ndarray] = input_port(np.ndarray)


@dataclass
class BalanceOutputs:
    """Independently measured interval change or endpoint in physical units."""

    endpoint: OutputPort[float] = output_port(float)


class WheelBalance(Node):
    """Rotor momentum balance using measured mean current, speed and housing T."""

    Inputs, Outputs = BalanceInputs, BalanceOutputs

    def __init__(self, tolerance, **kwargs):
        """Set forward and reverse tolerances to represent the same physical check."""
        super().__init__(**kwargs)
        self.o.endpoint.residual_policy = NumericResidual(atol=tolerance)
        self.i.source.residual_policy = NumericResidual(atol=tolerance / .04)

    def update(self, sim_time):
        """Predict delta h = dt (k_t mean_current - b(housing) mean_speed)."""
        speed, housing = self.i.context.read().value
        drag = 1.e-5 * np.exp(-.02 * (housing - 20.)) * speed
        self.o.endpoint.write(float(.04 * self.i.source.read().value - drag), sim_time)

    def reverse(self, sim_time, outputs, inputs):
        """Recover mean current for the same one-second balance, without new evidence."""
        if "context" not in inputs:
            return {}
        speed, housing = inputs["context"]
        drag = 1.e-5 * np.exp(-.02 * (housing - 20.)) * speed
        return {"source": float((outputs["endpoint"] + drag) / .04)}


class HousingBalance(Node):
    """Nominal cooling toward a known 20 C environment, with no uncommanded heat."""

    Inputs, Outputs = BalanceInputs, BalanceOutputs

    def __init__(self, tolerance, **kwargs):
        """Use equivalent end-temperature and reverse start-temperature residuals."""
        super().__init__(**kwargs)
        self.o.endpoint.residual_policy = NumericResidual(atol=tolerance)
        self.i.source.residual_policy = NumericResidual(atol=tolerance / np.exp(-1. / 8.))

    def update(self, sim_time):
        """Predict the end temperature from the measured beginning of the interval."""
        self.o.endpoint.write(float(20. + (self.i.source.read().value - 20.) * np.exp(-1. / 8.)), sim_time)

    def reverse(self, sim_time, outputs, inputs):
        """Invert the same nominal cooling equation to the starting temperature."""
        return {"source": float(20. + (outputs["endpoint"] - 20.) / np.exp(-1. / 8.))}


@dataclass(frozen=True)
class ResidualCalibration:
    """Training-only residual scales, later multiplied by a validation-selected factor."""

    wheel: float
    thermal: float


@dataclass
class ModelEvidence:
    """Cached physical evidence and its temporal interpretation; no truth inputs."""

    raw_status: np.ndarray
    thermal_status: np.ndarray
    scores: np.ndarray
    coverage: np.ndarray
    informative: np.ndarray
    status: np.ndarray
    temporal: dict
    latency_ms: np.ndarray


def interval_values(history):
    """Construct synchronous 1 s balance inputs solely from measured prefix channels.

    Rotor momentum is J*(relative_speed + body_rate). Interval mean channels are
    generated independently from high-rate sensor averaging. No interval exists
    at tick zero. Arrays returned here start at tick one, ending at the given tick.
    """
    h = np.asarray(history)
    mean_speed, mean_current = h[:, 1:, 11], h[:, 1:, 12]
    housing = .5 * (h[:, 1:, 4] + h[:, :-1, 4])
    delta_h = .003 * np.diff(h[..., 0] + h[..., 7], axis=1)
    prediction = .04 * mean_current - 1.e-5 * np.exp(-.02 * (housing - 20.)) * mean_speed
    thermal_prediction = 20. + (h[:, :-1, 4] - 20.) * np.exp(-1. / 8.)
    return mean_speed, mean_current, housing, delta_h, prediction, thermal_prediction


def calibrate_residuals(history, healthy_wheel, nominal_thermal):
    """Fit a 99.7% absolute-residual envelope on designated training episodes.

    Healthy-wheel calibration includes recovered thermal events. Thermal cooling
    calibration uses nominal episodes: the injected recovered pulse is still an
    upstream thermal fault. These masks are training curation, never inference.
    """
    _, _, _, delta, predicted, thermal = interval_values(history)
    wheel = np.abs(delta - predicted)[healthy_wheel]
    housing = np.abs(history[:, 1:, 4] - thermal)[nominal_thermal]
    if not wheel.size or not housing.size:
        raise ValueError("Calibration requires healthy-wheel and nominal-thermal training data")
    return ResidualCalibration(float(max(np.nanquantile(wheel, .997), 1.e-6)),
                               float(max(np.nanquantile(housing, .997), .01)))


def make_model(calibration):
    """Build independent wheel and thermal constraints with trusted telemetry anchors."""
    system = DiagnosisSystem(max_suspended=2)
    for name, node in (("wheel", WheelBalance(calibration.wheel, name="wheel")),
                       ("thermal", HousingBalance(calibration.thermal, name="thermal"))):
        system.add_node(node)
        system.bind_measurement(f"{name}_source", node.i.source, suspendable=False)
        system.bind_measurement(f"{name}_context", node.i.context, suspendable=False)
        system.bind_measurement(f"{name}_endpoint", node.o.endpoint, suspendable=False)
    system.initialize(time=0.)
    return system


def diagnose(history, calibration, *, monitor=None, progress=None):
    """Run actual canonical suspension search once per fresh telemetry interval."""
    h = np.asarray(history)
    n, ticks, _ = h.shape
    speed, current, housing, delta, prediction, thermal_prediction = interval_values(h)
    raw = np.full((n, ticks), UNRESOLVED)
    thermal = raw.copy()
    coverage = np.zeros((n, ticks, 2), dtype=bool)
    informative = np.zeros((n, ticks), dtype=bool)
    informative[:, 1:] = np.abs(speed) > 1.
    scores = np.full((n, ticks, 2), np.nan)
    scores[:, 1:, 0] = np.abs(delta - prediction) / calibration.wheel
    scores[:, 1:, 1] = np.abs(h[:, 1:, 4] - thermal_prediction) / calibration.thermal
    latencies = []
    labels = {DiagnosisStatus.CONSISTENT: CONSISTENT, DiagnosisStatus.ISOLATED: ISOLATED,
              DiagnosisStatus.UNRESOLVED: UNRESOLVED}
    for e in range(n):
        system = make_model(calibration)
        for t in range(1, ticks):
            j = t - 1
            if not np.isfinite(h[e, t]).all() or not np.isfinite(h[e, t - 1, :11]).all():
                continue
            values = {"wheel_source": float(current[e, j]),
                      "wheel_context": np.array([speed[e, j], housing[e, j]]),
                      "wheel_endpoint": float(delta[e, j]),
                      "thermal_source": float(h[e, t - 1, 4]),
                      "thermal_context": np.array([20.]),
                      "thermal_endpoint": float(h[e, t, 4])}
            start = perf_counter()
            result = system.step(float(t), values)
            latencies.append(1000. * (perf_counter() - start))
            raw[e, t], thermal[e, t] = labels[result.labels["wheel"]], labels[result.labels["thermal"]]
            coverage[e, t] = [result.coverage["wheel"], result.coverage["thermal"]]
        if progress is not None:
            progress(e + 1, n)
    status, facts = (monitor or TemporalMonitor()).evaluate(h[..., 4], raw, informative)
    return ModelEvidence(raw, thermal, scores, coverage, informative, status, facts, np.array(latencies))


def threshold_status(history, evidence, factor, *, monitor):
    """Reapply temporal confirmation to cached residuals at a new tolerance factor.

    In this particular graph each independent, anchored constraint is the only
    possible explanation for its residual. Re-thresholding is thus equivalent to
    another canonical search; tests verify this against real rescaled models.
    It is not a replacement suspension algorithm for general diagnostic graphs.
    """
    raw = np.where(evidence.scores[..., 0] > factor, ISOLATED, CONSISTENT)
    raw[~np.isfinite(evidence.scores[..., 0])] = UNRESOLVED
    return monitor.evaluate(history[..., 4], raw, evidence.informative)[0]
