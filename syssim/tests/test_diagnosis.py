"""Behavioral tests for model-based diagnosis using constraint suspension."""

from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest

from syssim.core import Node, NodeDifferential, NodeSystem, PortSample, input_port, output_port
from syssim.diagnosis import DiagnosisStatus as Status, DiagnosisSystem, NumericResidual, Residual, equality_residual


@pytest.fixture(scope="module")
def examples():
    """Load the example builders without changing package search paths."""
    path = Path(__file__).parents[1] / "example" / "diagnosis" / "common.py"
    spec = importlib.util.spec_from_file_location("diagnosis_example_models", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def frame(examples, *, position=None, offsets=None, command=None):
    """Construct public noiseless telemetry independently of diagnostic execution."""
    command = examples.COMMAND if command is None else command
    position = command if position is None else position
    values = {"command": np.array(command)}
    for i, beacon in enumerate(examples.BEACONS, 1):
        y = np.asarray(position) - beacon + np.asarray((offsets or {}).get(i, 0.))
        for j in range(1, 4):
            values[f"readout{i}_{j}"] = y.copy()
    return values


def isolated(result):
    """Extract only item names whose fault location is required by the evidence."""
    return {name for name, label in result.labels.items() if label == Status.ISOLATED}


def test_numeric_categorical_and_custom_residuals(examples):
    """Physical tolerances, categorical identity, and angle wrapping give distinct results."""
    assert NumericResidual(atol=0.1)([0., 1.], [0.05, 1.05]).score == pytest.approx(0.5)
    assert NumericResidual(atol=0., rtol=0.1)(10., 11.).score < 1
    assert NumericResidual(atol=0.)(0., 0.).score == 0
    assert equality_residual("open", "closed").score > 1
    assert examples.Gain().o.y.residual(True, False).score > 1
    port = examples.Gain().o.y
    port.residual_policy = lambda a, b: Residual((a - b + np.pi) % (2 * np.pi) - np.pi,
                                               abs((a - b + np.pi) % (2 * np.pi) - np.pi) / 0.1)
    assert port.residual(np.pi - 0.01, -np.pi + 0.01).score == pytest.approx(0.2)
    with pytest.raises(ValueError):
        NumericResidual(atol=-1.)
    with pytest.raises(ValueError):
        NumericResidual()([1., 2.], 1.)


def test_nominal_single_multiple_and_channel_faults(examples):
    """Redundancy isolates nodes and channels while preserving the configured fault bound."""
    model = examples.diagnostic_model("invertible")
    clean = model.step(0., frame(examples))
    assert clean.ready and not clean.detected and all(clean.coverage.values())
    single = model.step(0.1, frame(examples, offsets={1: [0., 4.]}))
    assert isolated(single) == {"branch1"}
    double = model.step(0.2, frame(examples, offsets={1: [0., 4.], 2: [2., 0.]}))
    assert isolated(double) == {"branch1", "branch2"}
    assert double.candidates[0].suspended == ("branch1", "branch2")
    values = frame(examples)
    values["readout2_3"] += 0.5
    assert isolated(model.step(0.3, values)) == {"readout2_3"}
    assert not model.step(0.4, frame(examples)).detected


def test_fault_bound_exhaustion_is_not_a_clean_bill_of_health(examples):
    """Two independent violations cannot be reported resolved by a single-item search."""
    model = examples.diagnostic_model("invertible")
    model.max_suspended = 1
    result = model.step(0., frame(examples, offsets={1: [0., 4.], 2: [2., 0.]}))
    assert result.detected and result.no_explanation and not result.candidates
    assert set(result.labels.values()) == {Status.UNRESOLVED}


def test_range_reflection_and_lost_coverage_remain_ambiguous(examples):
    """An actual geometric alternative and unavailable inverse evidence prevent isolation."""
    p = np.array([2., 1.])
    reflected = p * [1., -1.]
    beacons = np.array(examples.BEACONS)
    changed = beacons.copy()
    changed[0, 1] *= -1
    np.testing.assert_allclose(np.linalg.norm(p - changed, axis=1), np.linalg.norm(reflected - beacons, axis=1))
    values = {"command": p}
    for i, reading in enumerate(np.linalg.norm(p - changed, axis=1), 1):
        for j in range(1, 4):
            values[f"readout{i}_{j}"] = reading
    model = examples.diagnostic_model("noninvertible")
    result = model.step(0., values)
    assert result.detected and not isolated(result)
    candidates = {c.suspended: c for c in result.candidates}
    assert candidates[("branch1",)].fully_checked
    assert set(candidates[("plant",)].unchecked) == {"branch1", "branch2", "branch3"}
    assert result.labels["plant"] == result.labels["branch1"] == Status.UNRESOLVED


def test_forward_inverse_roundtrip_and_duplicate_observations_are_not_independent(examples):
    """A model cannot check itself using a command propagated forward and back."""
    model = DiagnosisSystem()
    gain = model.add_node(examples.Gain(name="gain"))
    model.bind_measurement("command", gain.i.u, suspendable=False)
    gain.o.y.residual_policy = NumericResidual(atol=0.)
    result = model.step(0., {"command": np.array([2., 1.])})
    assert not result.residuals and not result.coverage["gain"]
    assert result.labels["gain"] == Status.UNRESOLVED


def test_input_data_errors_and_stale_measurements(examples):
    """Missing/nonfinite/stale channels reduce coverage; invalid times do not advance history."""
    model = examples.diagnostic_model("invertible")
    values = frame(examples)
    values["readout1_1"] = np.array([np.nan, 1.])
    values["readout2_1"] = PortSample(np.ones(2), -1.)
    del values["readout3_1"]
    result = model.step(0., values)
    assert not result.detected
    assert set(result.unavailable) == {"readout1_1", "readout2_1", "readout3_1"}
    assert all(result.labels[k] == Status.UNRESOLVED for k in result.unavailable)
    for bad_time in (0., -1., float("nan")):
        with pytest.raises(ValueError):
            model.step(bad_time, frame(examples))
    with pytest.raises(ValueError):
        model.step(0.1, {"unknown": 1.})
    assert model._last_time == 0.


def test_returned_residual_arrays_do_not_alias_retained_history(examples):
    """A caller editing report data cannot modify the next frame's evidence."""
    model = examples.diagnostic_model("invertible")
    result = model.step(0., frame(examples))
    before = {key: [np.array(v.sample.value, copy=True) for v in values]
              for key, values in model._previous.items()}
    for residual in result.residuals:
        if isinstance(residual.left, np.ndarray):
            residual.left[:] = -999.
    for key, values in model._previous.items():
        for expected, value in zip(before[key], values):
            np.testing.assert_array_equal(value.sample.value, expected)


def test_graph_ownership_and_differential_opt_in(examples):
    """Shared simulation nodes, duplicate names, external links, and missing state hooks fail early."""
    simulator = NodeSystem()
    owned = simulator.add_node(examples.Gain(name="gain"))
    model = DiagnosisSystem()
    with pytest.raises(ValueError):
        model.add_node(owned)
    model.add_node(examples.Gain(name="gain"))
    with pytest.raises(ValueError):
        model.add_node(examples.Gain(name="gain"))
    external = examples.Gain(name="external")
    model.nodes[0].o.y >> external.i.u
    with pytest.raises(ValueError):
        model.initialize()

    class Unprepared(NodeDifferential):
        """A differential model that has not declared a diagnostic lifecycle."""

        def update(self, sim_time):
            """Supply the abstract simulation method without diagnostic state hooks."""

    with pytest.raises(TypeError):
        DiagnosisSystem().add_node(Unprepared(0.))


@pytest.mark.parametrize("initialization,first_ready", [("known", 1), ("warmup", 5)])
def test_state_initialization_history_and_reset(examples, initialization, first_ready):
    """Both initialization modes advance state once per ready frame and reset reproducibly."""
    model = examples.diagnostic_model("stateful", initialization)
    state = examples.INITIAL_STATE.copy()
    values_by_time = []
    for k in range(8):
        if k:
            a = np.exp(-0.1)
            state = a * state + (1 - a) * examples.COMMAND
        values = frame(examples, position=state)
        values_by_time.append(values)
        result = model.step(k / 10., values)
        assert result.ready == (k >= first_ready)
        assert not result.detected
    plant = model.nodes[0]
    assert plant.history_commits == 8 - first_ready
    np.testing.assert_allclose(plant.state, state)
    np.testing.assert_allclose(plant.o.y.read().value, state)
    assert plant.o.y.read().time == 0.7
    assert plant.i.u.read().time == 0.6
    model.reset(initial_states={"plant": examples.INITIAL_STATE} if initialization == "known" else None)
    assert not model._previous and plant.history_commits == 0
    for k, values in enumerate(values_by_time):
        result = model.step(k / 10., values)
    np.testing.assert_allclose(plant.state, state)


def test_differential_inverse_uses_previous_command_not_current_command(examples):
    """Changing commands distinguish a correct held-input inverse from a one-step timing error."""
    model = examples.diagnostic_model("stateful", "known")
    state = examples.INITIAL_STATE.copy()
    previous_command = np.array([4., 2.])
    model.step(0., frame(examples, position=state, command=previous_command))
    for k in range(1, 6):
        alpha = np.exp(-0.1)
        state = alpha * state + (1 - alpha) * previous_command
        command = np.array([2. + k, 1. - k])
        result = model.step(k / 10., frame(examples, position=state, command=command))
        assert result.ready and not result.detected
        assert any(r.time == (k - 1) / 10. and "plant" in r.right_sources + r.left_sources for r in result.residuals)
        previous_command = command


def test_missing_held_input_invalidates_readiness(examples):
    """A skipped drive sample cannot silently continue nominal integration."""
    model = examples.diagnostic_model("stateful", "known")
    values = frame(examples, position=examples.INITIAL_STATE)
    model.step(0., values)
    missing = dict(values)
    del missing["command"]
    assert model.step(0.1, missing).ready
    result = model.step(0.2, values)
    assert not result.ready
    assert all(label == Status.UNRESOLVED for label in result.labels.values())


def test_suspension_order_state_and_input_immutability(examples):
    """Speculative trials cannot change state, input arrays, or later diagnoses."""
    normal = examples.diagnostic_model("stateful", "known")
    alternate = examples.diagnostic_model("stateful", "known", reverse_order=True)
    normal.step(0., frame(examples, position=examples.INITIAL_STATE))
    alternate.step(0., frame(examples, position=examples.INITIAL_STATE))
    values = frame(examples, position=examples.INITIAL_STATE + [0.4, 0.2])
    copies = {k: v.copy() for k, v in values.items()}
    left = normal.step(0.1, values)
    alternate._prior_candidates = (("plant",), ("branch3", "branch2"))
    right = alternate.step(0.1, values)
    assert left.labels == right.labels and left.candidates == right.candidates
    a, b = normal.nodes[0], next(n for n in alternate.nodes if n.name == "plant")
    assert a.history_commits == b.history_commits == 1
    np.testing.assert_array_equal(a.state, b.state)
    for key in values:
        np.testing.assert_array_equal(values[key], copies[key])


def test_algebraic_cycles_are_rejected(examples):
    """A graph requiring an algebraic equation solver cannot silently report agreement."""
    model = DiagnosisSystem()
    a = model.add_node(examples.Gain(name="a"))
    b = model.add_node(examples.Gain(name="b"))
    a.o.y >> b.i.u
    b.o.y >> a.i.u
    with pytest.raises(ValueError, match="Algebraic cycles"):
        model.initialize()


def test_stale_model_output_is_an_error_and_leaves_frame_retryable(examples):
    """A stale prediction must not be compared against a fresh observation."""
    model = examples.diagnostic_model("invertible")
    node = model.nodes[0]

    def stale(time):
        """Deliberately publish a finite value with the wrong prediction timestamp."""
        node.o.y.write(examples.COMMAND, time - 1.)

    node.update = stale
    with pytest.raises(ValueError, match="timestamp"):
        model.step(0., frame(examples))
    assert model._last_time is None and node.o.y.read().value is None


def test_exception_rolls_back_runtime_ports_and_frame(examples):
    """A broken model must surface its error and leave the frame retryable."""
    model = examples.diagnostic_model("invertible")
    gain = model.nodes[0]
    original = gain.update

    def failing_update(time):
        """Mutate runtime and ports before raising, exercising exception restoration."""
        gain.speculative = [time]
        gain.o.y.write(np.array([99., 99.]), time)
        raise RuntimeError("broken model")

    gain.update = failing_update
    with pytest.raises(RuntimeError, match="broken model"):
        model.step(0., frame(examples))
    assert not hasattr(gain, "speculative") and gain.o.y.read().value is None
    assert model._last_time is None
    gain.update = original
    clean = model.step(0., frame(examples))
    assert not clean.detected and all(clean.coverage.values())


def test_connected_input_residual_policy_is_used():
    """A policy attached to an input can define its entire connected signal's comparison."""
    upstream = Adder(name="upstream")
    downstream = Adder(name="downstream")
    downstream.i.a.residual_policy = NumericResidual(atol=0.2)
    upstream.o.total >> downstream.i.a
    model = DiagnosisSystem()
    model.add_node(upstream)
    model.add_node(downstream)
    for name, port in (("a", upstream.i.a), ("b", upstream.i.b), ("sum", upstream.o.total)):
        model.bind_measurement(name, port, suspendable=False)
    result = model.step(0., {"a": 1., "b": 1., "sum": 2.1})
    # The inverse checks on a/b still use their independently configured tight bounds.
    output_checks = [r for r in result.residuals if r.port == "upstream.total"]
    assert output_checks and max(r.score for r in output_checks) == pytest.approx(0.5)


@dataclass
class AddInputs:
    """Two separately observed inputs for a conditional inverse relation."""

    a: object = input_port(float)
    b: object = input_port(float)


@dataclass
class AddOutputs:
    """Observed sum of the adder inputs."""

    total: object = output_port(float)


class Adder(Node):
    """Model with a partial inverse that depends on another known input."""

    Inputs, Outputs = AddInputs, AddOutputs

    def update(self, sim_time):
        """Compute the sum when both inputs are available."""
        self.o.total.write(self.i.a.read().value + self.i.b.read().value, sim_time)

    def reverse(self, sim_time, outputs, inputs):
        """Infer only the input whose counterpart is available."""
        if "a" in inputs:
            return {"b": outputs["total"] - inputs["a"]}
        if "b" in inputs:
            return {"a": outputs["total"] - inputs["b"]}
        return {}


def test_partial_inverse_and_shape_validation():
    """Known sibling inputs enable reverse propagation without circular assumptions."""
    model = DiagnosisSystem(max_suspended=1)
    node = model.add_node(Adder(name="sum"))
    model.bind_measurement("a", node.i.a, suspendable=False)
    model.bind_measurement("b", node.i.b, suspendable=False)
    model.bind_measurement("total", node.o.total, suspendable=False)
    result = model.step(0., {"a": 2., "b": 3., "total": 7.})
    assert isolated(result) == {"sum"}
    assert {r.port for r in result.residuals} == {"sum.a", "sum.b", "sum.total"}
    with pytest.raises(TypeError):
        model.step(0.1, {"a": "wrong type", "b": 3., "total": 5.})
