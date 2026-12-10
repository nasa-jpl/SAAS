"""Model-based diagnosis using constraint suspension.

Inspired by MARPLE: Fesq, Stephan, and McNamee (1992), "Modeling Power Systems
for Diagnosis: How Good is Good Enough?", https://doi.org/10.4271/929105.
This independently written engine uses finite forward/inverse propagation, not a
general nonlinear feasibility solver. Missing propagation remains explicit coverage.
"""

from copy import deepcopy
from dataclasses import dataclass
from enum import Enum
from graphlib import CycleError, TopologicalSorter
from itertools import combinations, product
from math import isclose, isfinite
from typing import Any, Mapping

import numpy as np

from syssim.core.node import Node, NodeDifferential
from syssim.core.port import InputPort, OutputPort, PortSample, validate_value
from .state import DiagnosisStateMixin, capture_runtime, restore_runtime


class DiagnosisStatus(str, Enum):
    """Evidence-based item labels, rather than probabilities of physical health."""

    CONSISTENT = "Consistent"
    ISOLATED = "Isolated"
    UNRESOLVED = "Unresolved"


@dataclass(frozen=True)
class ResidualEvidence:
    """One comparison with its signal, sample time, values, and source dependencies."""

    port: str
    time: float
    left: Any
    right: Any
    residual: Any
    score: float
    left_sources: tuple[str, ...]
    right_sources: tuple[str, ...]


@dataclass(frozen=True)
class CandidateDiagnosis:
    """An inclusion-minimal possible explanation, with remaining unchecked items."""

    suspended: tuple[str, ...]
    unchecked: tuple[str, ...]

    @property
    def fully_checked(self) -> bool:
        """Whether every remaining item participated in an independent check."""
        return not self.unchecked


@dataclass(frozen=True)
class DiagnosisResult:
    """Auditable diagnosis at one synchronous telemetry frame."""

    time: float
    ready: bool
    detected: bool
    labels: Mapping[str, DiagnosisStatus]
    candidates: tuple[CandidateDiagnosis, ...]
    residuals: tuple[ResidualEvidence, ...]
    coverage: Mapping[str, bool]
    unavailable: tuple[str, ...]
    max_suspended: int
    trials: tuple[tuple[str, ...], ...]
    no_explanation: bool = False


@dataclass(frozen=True)
class _Binding:
    """Associate an independently suspendable telemetry channel with a graph port."""

    port: Any
    suspendable: bool


@dataclass(frozen=True)
class _Value:
    """A signal value whose support prevents circular evidence and enables retraction."""

    sample: PortSample
    support: frozenset[str]
    generated: float


def _available(value):
    """Treat absent/nonfinite numeric payloads as unavailable, preserving custom types."""
    if value is None:
        return False
    array = np.asarray(value)
    return bool(np.isfinite(array).all()) if array.dtype.kind in "iufc" else True


def _capture(node):
    """Capture node runtime and mutable parameter values for a transactional call."""
    state = node.capture_diagnosis_state() if isinstance(node, DiagnosisStateMixin) else capture_runtime(node)
    params = [(p, deepcopy(p._value), p._time, deepcopy(p._nominal_value)) for p in node.iter_parameters()]
    return state, params


def _restore(node, snapshot):
    """Restore runtime and parameters after either successful or failed evaluation."""
    state, params = snapshot
    if isinstance(node, DiagnosisStateMixin):
        node.restore_diagnosis_state(state)
    else:
        restore_runtime(node, state)
    for parameter, value, time, nominal in params:
        parameter._value, parameter._time, parameter._nominal_value = deepcopy(value), time, deepcopy(nominal)


class DiagnosisSystem:
    """Own a nominal graph and search bounded combinations of suspended constraints.

    Nodes must use deterministic, side-effect-free model calculations apart from
    their ports and captured runtime state. Files, global variables, configuration,
    and graph topology must not be mutated by update/reverse methods.
    Observations are synchronous; historical values are retained for one interval.
    """

    def __init__(self, *, max_suspended=2):
        """Set the maximum explanation cardinality; all combinations within it are searched."""
        if isinstance(max_suspended, bool) or not isinstance(max_suspended, int) or max_suspended < 0:
            raise ValueError("max_suspended must be a nonnegative integer")
        self.max_suspended = max_suspended
        self._nodes = []
        self._bindings = {}
        self._initialized = False
        self._previous = {}
        self._last_time = None
        self._prior_candidates = ()

    @property
    def nodes(self):
        """Return the nodes owned exclusively by this diagnosis system."""
        return tuple(self._nodes)

    def add_node(self, node: Node, *, suspendable=True):
        """Register an unowned node with a globally unique diagnostic name."""
        if self._initialized:
            raise RuntimeError("Build the graph before initializing diagnosis")
        if node._system is not None:
            raise ValueError("Diagnosis requires separate, unowned model nodes")
        node.name = node.name or f"{type(node).__name__}-{len(self._nodes)}"
        if node.name in self._names():
            raise ValueError(f"Duplicate diagnostic name: {node.name}")
        if isinstance(node, NodeDifferential) and not isinstance(node, DiagnosisStateMixin):
            raise TypeError("Differential diagnosis nodes must implement DiagnosisStateMixin")
        node._system = self
        node._diagnosis_suspendable = bool(suspendable)
        self._nodes.append(node)
        return node

    def bind_measurement(self, name, port, *, suspendable=True):
        """Bind a channel to a port; use suspendable=False for trusted commands."""
        if self._initialized:
            raise RuntimeError("Bind measurements before initializing diagnosis")
        if not isinstance(port, (InputPort, OutputPort)) or port.node not in self._nodes:
            raise ValueError("A measurement must bind to an owned input or output port")
        if not isinstance(name, str) or not name or name in self._names():
            raise ValueError(f"Invalid or duplicate diagnostic name: {name!r}")
        self._bindings[name] = _Binding(port, bool(suspendable))

    def _names(self):
        """Collect registered names, including trusted bindings."""
        return {node.name for node in self._nodes} | set(self._bindings)

    def initialize(self, *, time=0.0, initial_states=None):
        """Reset models and optionally seed trusted differential states at time.

        Supply the first command/measurement frame at this same time through step()
        to seed held-input history. Without a trusted state, the model's warm-up
        hook must establish readiness. Ordinary algebraic graphs need no warm-up.
        """
        if not isfinite(time):
            raise ValueError("Initial time must be finite")
        states = initial_states or {}
        state_names = {n.name for n in self._nodes if isinstance(n, DiagnosisStateMixin)}
        if set(states) - state_names:
            raise ValueError("Initial states must name registered stateful nodes")
        for node in self._nodes:
            for port in node.iter_ports():
                peers = ([port.source] if isinstance(port, InputPort) and port.source else
                         port.input_ports if isinstance(port, OutputPort) else [])
                if any(peer.node not in self._nodes for peer in peers):
                    raise ValueError("Diagnosis graph contains a connection to an unowned node")
        try:
            tuple(TopologicalSorter({n: n.depends() for n in self._nodes}).static_order())
        except CycleError as exc:
            raise ValueError("Algebraic cycles are not supported; differential state must break feedback") from exc
        self._comparators = {}
        for node in self._nodes:
            for port in node.iter_ports():
                root = self._root(port)
                selected = self._comparators.setdefault(root, root)
                if port.residual_policy is not None:
                    if selected.residual_policy is not None and selected.residual_policy != port.residual_policy:
                        raise ValueError(f"Connected ports must share one residual policy: {root.full_name}")
                    self._comparators[root] = port
        # Preserve construction-time runtime so reset also resets custom histories.
        if not self._initialized:
            self._original = {n: _capture(n) for n in self._nodes}
        for node in self._nodes:
            _restore(node, self._original[node])
            node.initialize()
            if isinstance(node, DiagnosisStateMixin):
                node.initialize_diagnosis(time, deepcopy(states.get(node.name)))
            for port in node.iter_ports():
                port._sample = PortSample(None, float("nan"))
        self._initial_time = float(time)
        self._previous, self._prior_candidates, self._last_time = {}, (), None
        self._initialized = True

    def reset(self, *, time=0.0, initial_states=None):
        """Clear diagnosis history and reinitialize the existing graph."""
        self.initialize(time=time, initial_states=initial_states)

    @staticmethod
    def _root(port):
        """Represent connected ports by their common output signal."""
        return port.source if isinstance(port, InputPort) and port.source is not None else port

    def _call(self, node, time, inputs, outputs=None):
        """Evaluate a node transactionally and return values plus speculative next state."""
        before = _capture(node)
        touched = set(node.iter_ports())
        for port in node.iter_output_ports():
            touched.update(port.input_ports)
        samples = {port: deepcopy(port.read()) for port in touched}
        try:
            if outputs is None:
                # Unwritten outputs must never reuse a value from an earlier call.
                for port in node.iter_output_ports():
                    port._sample = PortSample(None, float("nan"))
                values = node.run_step(time, deepcopy(inputs))
            else:
                values = node.reverse(time, deepcopy(outputs), deepcopy(inputs))
            return deepcopy(dict(values)), _capture(node)
        finally:
            _restore(node, before)
            for port, sample in samples.items():
                port._sample = sample

    def step(self, time, values) -> DiagnosisResult:
        """Diagnose a fresh frame, then commit exactly one ordinary model advancement."""
        time = float(time)
        if not isfinite(time) or (self._last_time is not None and time <= self._last_time):
            raise ValueError("Analysis times must be finite and strictly increasing")
        if set(values) - set(self._bindings):
            raise ValueError(f"Unknown measurement bindings: {set(values) - set(self._bindings)}")
        if not self._initialized:
            self.initialize(time=time)
        if time < self._initial_time:
            raise ValueError("Analysis time precedes initialization")
        snapshots = {n: _capture(n) for n in self._nodes}
        port_samples = {p: deepcopy(p.read()) for n in self._nodes for p in n.iter_ports()}
        try:
            return self._step(time, values)
        except Exception:
            for node, snapshot in snapshots.items():
                _restore(node, snapshot)
            for port, sample in port_samples.items():
                port._sample = sample
            raise

    def _step(self, time, values):
        """Validate a frame, search explanations, and atomically publish next history."""
        seeds, unavailable = {}, []
        for name, binding in self._bindings.items():
            sample = values.get(name, PortSample(None, time))
            sample = sample if isinstance(sample, PortSample) else PortSample(sample, time)
            if not isclose(sample.time, time, rel_tol=0, abs_tol=1e-9) or not _available(sample.value):
                unavailable.append(name)
                continue
            p = binding.port
            validate_value(sample.value, p._value_type, dtype=p._dtype, shape=p._shape, label=name)
            key = (self._root(p), time)
            seeds.setdefault(key, []).append(_Value(PortSample(deepcopy(sample.value), time), frozenset({name}), time))
        facts, residuals, coverage, next_states = self._trial(time, seeds, frozenset())
        stateful = [n for n in self._nodes if isinstance(n, DiagnosisStateMixin)]
        ready = all(n._diagnosis_ready and n in next_states for n in stateful)
        detected = ready and any(r.score > 1 for r in residuals)
        names = sorted(n.name for n in self._nodes if n._diagnosis_suspendable)
        names += sorted(k for k, b in self._bindings.items() if b.suspendable)
        names = sorted(names)
        candidates, trials = [], []
        if detected:
            conflicts = [set(r.left_sources) | set(r.right_sources) for r in residuals if r.score > 1]
            all_sets = [tuple(c) for size in range(1, min(self.max_suspended, len(names)) + 1)
                        for c in combinations(names, size)]
            prior = [c for c in self._prior_candidates if c in all_sets]
            for suspended in prior + [c for c in all_sets if c not in prior]:
                removed = frozenset(suspended)
                # An unaffected contradiction is already a proof against this set.
                if any(not removed & conflict for conflict in conflicts):
                    continue
                if any(c.fully_checked and set(c.suspended) < removed for c in candidates):
                    continue
                trials.append(suspended)
                _, checks, checked, _ = self._trial(time, seeds, removed)
                if not any(r.score > 1 for r in checks):
                    unchecked = tuple(sorted(k for k, v in checked.items() if not v))
                    candidates.append(CandidateDiagnosis(suspended, unchecked))
            candidates = [c for c in candidates if not any(set(d.suspended) < set(c.suspended) for d in candidates)]
            candidates.sort(key=lambda c: (len(c.suspended), c.suspended))
        possible = set().union(*(set(c.suspended) for c in candidates)) if candidates else set()
        required = set.intersection(*(set(c.suspended) for c in candidates)) if candidates else set()
        supported = any(c.fully_checked for c in candidates)
        labels = {}
        for name in coverage:
            if ready and name in required and supported:
                labels[name] = DiagnosisStatus.ISOLATED
            elif not ready or name in possible or not coverage[name] or (detected and not candidates):
                labels[name] = DiagnosisStatus.UNRESOLVED
            else:
                labels[name] = DiagnosisStatus.CONSISTENT
        # Warm-up consumes inferred telemetry, whereas prediction commits its own
        # unsuspended state. Suspension trials can never re-anchor the model.
        for node in self._nodes:
            if node in next_states:
                snapshot, inputs, outputs = next_states[node]
                _restore(node, snapshot)
                # Publish the ordinary evaluation without propagating writes over
                # another node's transaction or replacing its actual held inputs.
                for port in node.iter_input_ports():
                    port._sample = deepcopy(inputs[port.attr_name])
                for port in node.iter_output_ports():
                    port._sample = deepcopy(outputs[port.attr_name])
                if isinstance(node, DiagnosisStateMixin):
                    node.commit_diagnosis_history(time, inputs, outputs)
            elif isinstance(node, DiagnosisStateMixin):
                if node._diagnosis_ready and time == node._diagnosis_time:
                    continue  # A trusted state needs a first frame to seed held inputs.
                inputs, outputs = self._node_values(node, time, facts)
                if node._diagnosis_ready:
                    node.initialize_diagnosis(time)
                node._diagnosis_ready = bool(node.prepare_diagnosis(time, inputs, outputs))
                node._diagnosis_time = time
        result = DiagnosisResult(time, ready, bool(detected), labels, tuple(candidates), tuple(residuals),
                                 coverage, tuple(unavailable), self.max_suspended, tuple(trials),
                                 bool(detected and not candidates))
        # Returned residual arrays must not expose the next frame's private history.
        self._previous = {key: deepcopy(val) for key, val in facts.items() if key[1] == time}
        self._prior_candidates = tuple(c.suspended for c in candidates)
        self._last_time = time
        return result

    def _node_values(self, node, time, facts):
        """Collect current values independent of a node for its warm-up hook."""
        sections = []
        for ports in (node.iter_input_ports(), node.iter_output_ports()):
            section = {}
            for port in ports:
                options = self._options(facts, port, time, node.name)
                if options:
                    section[port.attr_name] = deepcopy(options[0].sample.value)
            sections.append(section)
        return sections

    def _options(self, facts, port, time, exclude):
        """Prefer live observation anchors, excluding derivations through the target node."""
        entries = facts.get((self._root(port), time), ())
        anchored = [v for v in entries if len(v.support) == 1 and next(iter(v.support)) in self._bindings]
        usable = [v for v in (anchored or entries) if exclude not in v.support]
        return sorted(usable, key=lambda v: (len(v.support), tuple(sorted(v.support))))

    def _trial(self, time, seeds, suspended):
        """Propagate finite independent paths and assess coverage under one suspension."""
        facts = {key: [v for v in entries if not v.support & suspended]
                 for key, entries in self._previous.items()}
        for key, entries in seeds.items():
            facts[key] = [v for v in entries if not v.support & suspended]
        seen, next_states = set(), {}
        changed = True
        while changed:
            changed = False
            for node in sorted(self._nodes, key=lambda n: n.name):
                if node.name in suspended:
                    continue
                stateful = isinstance(node, DiagnosisStateMixin)
                if stateful and (not node._diagnosis_ready or time <= node._diagnosis_time):
                    continue
                input_time = node.diagnosis_input_time(time) if stateful else time
                in_ports, out_ports = tuple(node.iter_input_ports()), tuple(node.iter_output_ports())
                forward_options = [self._options(facts, p, input_time, node.name) for p in in_ports]
                if all(forward_options):
                    for chosen in product(*forward_options):
                        signature = (node.name, "forward", tuple(v.support for v in chosen))
                        if signature in seen:
                            continue
                        seen.add(signature)
                        inputs = {p.attr_name: v.sample for p, v in zip(in_ports, chosen)}
                        outputs, after = self._call(node, time, inputs)
                        if all(_available(s.value) and isclose(s.time, time, rel_tol=0, abs_tol=1e-9)
                               for s in outputs.values()) and len(outputs) == len(out_ports):
                            next_states.setdefault(node, (after, inputs, outputs))
                        support = frozenset({node.name}).union(*(v.support for v in chosen))
                        for p in out_ports:
                            sample = outputs[p.attr_name]
                            if _available(sample.value) and not isclose(sample.time, time, rel_tol=0, abs_tol=1e-9):
                                raise ValueError(f"{node.name}.update must timestamp outputs at the analysis time")
                            changed |= self._add(facts, p, outputs[p.attr_name], support, time)
                output_options = [self._options(facts, p, time, node.name) for p in out_ports]
                if not out_ports or not all(output_options):
                    continue
                # Omit the desired input so an inverse cannot confirm its own seed.
                for target in in_ports:
                    others = [p for p in in_ports if p is not target]
                    options = [self._options(facts, p, input_time, node.name) or [None] for p in others]
                    for chosen in product(*output_options, *options):
                        signature = (node.name, "reverse", target.attr_name,
                                     tuple(v.support if v else None for v in chosen))
                        if signature in seen:
                            continue
                        seen.add(signature)
                        out_values = {p.attr_name: v.sample.value for p, v in zip(out_ports, chosen)}
                        in_values = {p.attr_name: v.sample.value for p, v in zip(others, chosen[len(out_ports):]) if v}
                        inferred, _ = self._call(node, time, in_values, out_values)
                        if set(inferred) - {p.attr_name for p in in_ports}:
                            raise ValueError(f"{node.name}.reverse returned an unknown input")
                        if target.attr_name in inferred:
                            value = inferred[target.attr_name]
                            sample = value if isinstance(value, PortSample) else PortSample(value, time)
                            if sample.time not in (time, self._last_time):
                                raise ValueError("Inverse samples must address this frame or the previous frame")
                            support = frozenset({node.name}).union(*(v.support for v in chosen if v))
                            changed |= self._add(facts, target, sample, support, time)
        coverage = {n.name: False for n in self._nodes if n.name not in suspended}
        coverage.update({k: False for k, b in self._bindings.items() if b.suspendable and k not in suspended})
        residuals = []
        for (root, sample_time), entries in facts.items():
            for left, right in combinations(entries, 2):
                # Only comparisons involving a current calculation count in this
                # slice; old sensor disagreements cannot become stale detections.
                if sample_time != time and left.generated != time and right.generated != time:
                    continue
                if left.support == right.support:
                    continue
                residual = self._comparators[root].residual(left.sample.value, right.sample.value)
                for name in left.support ^ right.support:
                    if name in coverage:
                        coverage[name] = True
                residuals.append(ResidualEvidence(root.full_name, sample_time, left.sample.value, right.sample.value,
                                                 residual.value, residual.score, tuple(sorted(left.support)),
                                                 tuple(sorted(right.support))))
        present = set().union(*(v.support for entries in seeds.values() for v in entries)) if seeds else set()
        for name, binding in self._bindings.items():
            if binding.suspendable and name in coverage and name not in present:
                coverage[name] = False
        return facts, residuals, coverage, next_states

    def _add(self, facts, port, sample, support, generated):
        """Insert one non-circular derivation per support set at a signal and timestamp."""
        if not _available(sample.value):
            return False
        entries = facts.setdefault((self._root(port), sample.time), [])
        if any(v.support == support for v in entries):
            return False
        entries.append(_Value(deepcopy(sample), support, generated))
        return True
