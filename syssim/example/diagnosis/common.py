"""Reproducible examples of model-based diagnosis using constraint suspension.

MARPLE inspiration: Fesq et al. (1992), https://doi.org/10.4271/929105.
Only commands and noisy readouts cross from the simulator to the diagnostic model.
"""

import argparse
import csv
from dataclasses import asdict, dataclass, make_dataclass
import json
from pathlib import Path
from typing import Any

import numpy as np
from rich.console import Console
from rich.table import Table

from syssim.core import InputPort, Node, NodeDifferential, NodeSystem, OutputPort, input_port, output_port
from syssim.diagnosis import DiagnosisStateMixin, DiagnosisStatus, DiagnosisSystem, NumericResidual
from syssim.core.port import PortSample
from syssim.fault import FaultSchedule, TransformFault
from syssim.nodes.source import NodeConstant


BEACONS = (np.array([0., 2.]), np.array([-1., 0.]), np.array([1., 0.]))
INITIAL_STATE = np.array([2., 1.])
COMMAND = np.array([3., 1.5])
CHANNELS = tuple(f"readout{i}_{j}" for i in range(1, 4) for j in range(1, 4))


@dataclass
class ModelInputs:
    """Input signal with tolerances wide enough for the declared noise/mismatch."""

    u: InputPort[Any] = input_port(Any, residual=NumericResidual(atol=0.05))


@dataclass
class ModelOutputs:
    """Output signal with the same physical residual units as its input."""

    y: OutputPort[Any] = output_port(Any, residual=NumericResidual(atol=0.05))


class Gain(Node):
    """Invertible algebraic position model with a small simulator-only gain mismatch."""

    Inputs, Outputs = ModelInputs, ModelOutputs

    def __init__(self, gain=1., **kwargs):
        """Store a fixed, nonzero gain for this model instance."""
        super().__init__(**kwargs)
        self.gain = gain

    def update(self, sim_time):
        """Map the command into position."""
        self.o.y.write(self.gain * self.i.u.read().value, sim_time)

    def reverse(self, sim_time, outputs, inputs):
        """Recover the command uniquely from position."""
        return {"u": outputs["y"] / self.gain}


class Branch(Node):
    """A vector displacement or noninvertible scalar range to a known beacon."""

    Inputs, Outputs = ModelInputs, ModelOutputs

    def __init__(self, beacon, *, ranges=False, **kwargs):
        """Choose vector or scalar geometry while preserving graph topology."""
        super().__init__(**kwargs)
        self.beacon = np.asarray(beacon)
        self.ranges = ranges

    def measure(self, position, offset=0.):
        """Compute the measurement, optionally with a simulated calibration displacement."""
        delta = position - (self.beacon + offset)
        return float(np.linalg.norm(delta)) if self.ranges else delta

    def update(self, sim_time):
        """Publish the geometric measurement."""
        self.o.y.write(self.measure(self.i.u.read().value), sim_time)

    def reverse(self, sim_time, outputs, inputs):
        """Invert vector displacement; a scalar range intentionally has no unique inverse."""
        return {} if self.ranges else {"u": outputs["y"] + self.beacon}


class DynamicPlant(DiagnosisStateMixin, NodeDifferential):
    """First-order position dynamics with an exact held-input interval solution."""

    Inputs, Outputs = ModelInputs, ModelOutputs

    def __init__(self, tau=1., **kwargs):
        """Set the time constant and explicit initial physical state."""
        super().__init__(INITIAL_STATE, **kwargs)
        self.tau = tau
        self.i.u.residual_policy = NumericResidual(atol=0.25)

    def initialize(self):
        """Reset integration and warm-up history for a repeatable run."""
        self.reset_state()
        self._t = 0.
        self._warmup_count = 0
        self.history_commits = 0

    def initialize_diagnosis(self, time, state=None):
        """Align the integration clock with trusted state or the next warm-up window."""
        super().initialize_diagnosis(time, state)
        self._t = time
        self._warmup_count = 0

    def prepare_diagnosis(self, time, inputs, outputs):
        """Use five assumed-healthy telemetry frames, anchoring to the latest position."""
        if "y" not in outputs or "u" not in inputs:
            return False
        self.state = np.asarray(outputs["y"]).copy()
        self._t = time
        self._warmup_count += 1
        return self._warmup_count >= 5

    def update(self, sim_time):
        """Integrate using the command held over the elapsed interval."""
        sample = self.i.u.read()
        u = np.zeros(2) if sample.value is None else sample.value
        alpha = np.exp(-(sim_time - self._t) / self.tau)
        self.state = alpha * self.state + (1. - alpha) * u
        self._t = sim_time
        self.o.y.write(self.state.copy(), sim_time)

    def reverse(self, sim_time, outputs, inputs):
        """Infer the previous held command, preserving its timestamp."""
        alpha = np.exp(-(sim_time - self._t) / self.tau)
        if alpha == 1.:
            return {}
        u = (outputs["y"] - alpha * self.state) / (1. - alpha)
        return {"u": PortSample(u, self._diagnosis_time)}

    def commit_diagnosis_history(self, time, inputs, outputs):
        """Count committed advances to expose accidental advancement during trials."""
        super().commit_diagnosis_history(time, inputs, outputs)
        self.history_commits += 1


class Readout(Node):
    """An independent noisy telemetry channel in the simulation only."""

    Inputs, Outputs = ModelInputs, ModelOutputs

    def __init__(self, seed, **kwargs):
        """Assign an independent reproducible generator to each readout."""
        super().__init__(**kwargs)
        self.seed = seed

    def initialize(self):
        """Reset random draws for reproducible simulations."""
        self.rng = np.random.default_rng(self.seed)

    def update(self, sim_time):
        """Add Gaussian measurement noise after any branch-level fault."""
        value = self.i.u.read().value
        noisy = value + self.rng.normal(0., 0.002, size=np.shape(value))
        self.o.y.write(noisy, sim_time)


class CalibrationFault(TransformFault):
    """Represent a wrong beacon calibration as a fresh output transformation."""

    def __init__(self, offset, **kwargs):
        """Set the calibration displacement without modifying persistent parameters."""
        super().__init__(**kwargs)
        self.offset = np.asarray(offset)

    def transform(self, value, *, context, target):
        """Recompute the simulated reading using the displaced beacon."""
        branch = target.node
        return branch.measure(branch.i.u.read().value, self.offset)


class ChannelBiasFault(TransformFault):
    """Bias one readout while the other channels continue to observe the same branch."""

    def transform(self, value, *, context, target):
        """Add a readily detectable bias to the current reading."""
        return value + 0.5


class DriveLossFault(TransformFault):
    """Reduce applied drive inside the stateful component's command boundary."""

    def transform(self, value, *, context, target):
        """Halve the fresh input while the observed command remains unchanged."""
        return 0.5 * value


RecorderInputs = make_dataclass("RecorderInputs", [(name, InputPort[Any], input_port(Any))
                                                 for name in ("command", *CHANNELS)])
RecorderInputs.__doc__ = "Command and readout signals recorded at the end of each simulation step."


class Recorder(Node):
    """Collect only the public command/readout streams needed by diagnosis."""

    Inputs = RecorderInputs

    def initialize(self):
        """Start a fresh in-memory telemetry recording."""
        self.rows = []

    def update(self, sim_time):
        """Copy one complete synchronized frame after all readouts have updated."""
        self.rows.append((sim_time, {p.attr_name: PortSample(np.array(p.read().value, copy=True), sim_time)
                                    for p in self.iter_input_ports()}))


def simulate(kind, seed):
    """Generate the full simulation without exposing injected faults or state to diagnosis."""
    system = NodeSystem()
    command = system.add_node(NodeConstant(COMMAND, name="source"))
    plant = system.add_node(DynamicPlant(tau=1.02, name="plant") if kind == "stateful"
                            else Gain(1.002, name="plant"))
    command.o.constant_out >> plant.i.u
    recorder = Recorder(name="recorder")
    command.o.constant_out >> recorder.i.command
    for i, beacon in enumerate(BEACONS, 1):
        branch = system.add_node(Branch(beacon, ranges=kind == "noninvertible", name=f"branch{i}"))
        plant.o.y >> branch.i.u
        for j in range(1, 4):
            name = f"readout{i}_{j}"
            readout = system.add_node(Readout(seed * 100 + i * 10 + j, name=name))
            branch.o.y >> readout.i.u
            readout.o.y >> getattr(recorder.i, name)
            if kind == "invertible" and i == j == 1:
                system.add_faults(ChannelBiasFault(name="channel-bias", targets=[readout.o.y],
                                                   schedule=FaultSchedule(12., 2.)))
        if kind != "stateful" and (i == 1 or (i == 2 and kind == "invertible")):
            offset = [0., -4.] if i == 1 else [2., 0.]
            start, duration = (5., 5.) if i == 1 else (7., 2.)
            system.add_faults(CalibrationFault(offset, name=f"calibration-{i}", targets=[branch.o.y],
                                               schedule=FaultSchedule(start, duration)))
    if kind == "stateful":
        system.add_faults(DriveLossFault(name="drive-loss", targets=[plant.i.u], schedule=FaultSchedule(5., 5.)))
    system.add_node(recorder)
    system.simulate(20., dt=0.1, show_progress=False)
    return recorder.rows


def diagnostic_model(kind, initialization="warmup", *, reverse_order=False):
    """Build a separate nominal graph, with no references into the simulator."""
    system = DiagnosisSystem(max_suspended=2)
    plant = DynamicPlant(name="plant") if kind == "stateful" else Gain(name="plant")
    branches = [Branch(b, ranges=kind == "noninvertible", name=f"branch{i}") for i, b in enumerate(BEACONS, 1)]
    nodes = [plant, *branches]
    for node in reversed(nodes) if reverse_order else nodes:
        system.add_node(node)
    system.bind_measurement("command", plant.i.u, suspendable=False)
    for i, branch in enumerate(branches, 1):
        plant.o.y >> branch.i.u
        for j in range(1, 4):
            system.bind_measurement(f"readout{i}_{j}", branch.o.y)
    states = {"plant": INITIAL_STATE} if kind == "stateful" and initialization == "known" else None
    system.initialize(time=0., initial_states=states)
    return system


def expected_items(kind, time):
    """Define acceptance windows separately from the diagnostic model and its inputs."""
    if kind == "stateful":
        return {"plant"} if 5. <= time < 10. else set()
    items = {"branch1"} if 5. <= time < 10. else set()
    if kind == "invertible":
        if 7. <= time < 9.:
            items.add("branch2")
        if 12. <= time < 14.:
            items.add("readout1_1")
    return items


def evaluate(kind, seed=0, initialization="warmup", *, console=None):
    """Run a complete example and verify detection, isolation/ambiguity, and recovery."""
    model = diagnostic_model(kind, initialization)
    alternate = diagnostic_model(kind, initialization, reverse_order=True) if kind == "stateful" else None
    rows, failures, previous = [], [], None
    table = Table(title=f"Model-based diagnosis using constraint suspension: {kind}")
    for name in ("Time", "Ready", "Status", "Explanations", "Unchecked", "Peak score"):
        table.add_column(name)
    for time, measurements in simulate(kind, seed):
        result = model.step(time, measurements)
        isolated = {k for k, v in result.labels.items() if v == DiagnosisStatus.ISOLATED}
        expected = expected_items(kind, time)
        if alternate is not None:
            alternate._prior_candidates = ()  # Disable reuse to check the same result independently.
            other = alternate.step(time, measurements)
            if (result.labels, result.candidates, result.ready) != (other.labels, other.candidates, other.ready):
                failures.append(f"{time:g}: ordering changed diagnosis")
            if not np.array_equal(model.nodes[0].state, next(n for n in alternate.nodes if n.name == "plant").state):
                failures.append(f"{time:g}: ordering changed state")
        if result.ready:
            if expected and not result.detected:
                failures.append(f"{time:g}: missed detection")
            if kind == "noninvertible" and expected:
                alternatives = {c.suspended for c in result.candidates}
                if not {("plant",), ("branch1",)} <= alternatives or isolated:
                    failures.append(f"{time:g}: geometric ambiguity was not retained")
            elif expected and isolated != expected:
                failures.append(f"{time:g}: expected {sorted(expected)}, isolated {sorted(isolated)}")
            healthy = not expected and not (kind == "stateful" and 10. <= time < 15.)
            if healthy and result.detected:
                failures.append(f"{time:g}: false detection in a healthy interval")
        worst = max(result.residuals, key=lambda r: r.score, default=None)
        row = {"time": time, "ready": result.ready, "detected": result.detected,
               "labels": {k: v.value for k, v in result.labels.items()},
               "candidates": [asdict(c) for c in result.candidates], "coverage": dict(result.coverage),
               "max_score": worst.score if worst else 0., "worst_residual": asdict(worst) if worst else None,
               "trials": len(result.trials), "measurements": {k: v.value for k, v in measurements.items()}}
        rows.append(row)
        signature = (result.ready, tuple(result.labels.items()), result.candidates)
        if signature != previous:
            description = " | ".join(" + ".join(c.suspended) for c in result.candidates) or "—"
            color = "red" if isolated else "yellow" if result.detected or not result.ready else "green"
            status = "Isolated" if isolated else "Unresolved" if result.detected or not result.ready else "Consistent"
            unchecked = " | ".join(f"{'+'.join(c.suspended)}: {len(c.unchecked)}" for c in result.candidates
                                   if c.unchecked) or str(sum(not c for c in result.coverage.values()))
            table.add_row(f"{time:.1f}", str(result.ready), f"[{color}]{status}[/{color}]", f"[{color}]{description}[/{color}]",
                          unchecked, f"{row['max_score']:.2f}")
            previous = signature
    if kind == "stateful":
        plant = next(n for n in model.nodes if n.name == "plant")
        if plant.history_commits != sum(row["ready"] for row in rows):
            failures.append("State advanced a different number of times than ready frames")
    first_ready = (1 if initialization == "known" else 5) if kind == "stateful" else 0
    if len(rows) != 200 or any(abs(row["time"] - k * 0.1) > 1e-9 for k, row in enumerate(rows)):
        failures.append("The complete 20-second, 0.1-second-step simulation was not recorded")
    if any(row["ready"] != (k >= first_ready) for k, row in enumerate(rows)):
        failures.append("Diagnosis did not initialize and remain ready at the expected cadence")
    summary = {"example": kind, "seed": seed, "initialization": initialization if kind == "stateful" else None,
               "frames": len(rows), "ready_frames": sum(r["ready"] for r in rows),
               "passed": not failures, "failures": failures, "noise_std": 0.002,
               "simulation_coefficient": 1.02 if kind == "stateful" else 1.002,
               "model_coefficient": 1.0, "max_suspended": 2}
    if console:
        console.print(table)
        console.print("Scores above 1 exceed the configured tolerance. Unchecked counts expose missing evidence.")
        console.print("[green]PASS[/green]" if summary["passed"] else "[red]FAIL[/red]", summary)
    return rows, summary


def _json_value(value):
    """Convert numerical arrays/scalars in diagnostic evidence to portable JSON."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported JSON value: {type(value)}")


def main(kind):
    """Run a CLI example, print Rich evidence, and save machine-readable products."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--initialization", choices=("known", "warmup"), default="warmup")
    parser.add_argument("--output-dir", type=Path,
                        default=Path("/mnt/data1/saas-workdir/reports/constraint-suspension"))
    args = parser.parse_args()
    rows, summary = evaluate(kind, args.seed, args.initialization, console=Console())
    save_products(args.output_dir, rows, summary)
    if not summary["passed"]:
        raise SystemExit(1)


def save_products(output_dir, rows, summary):
    """Write telemetry, residual evidence, diagnoses, and acceptance results for one run."""
    kind, mode, seed = summary["example"], summary["initialization"] or "algebraic", summary["seed"]
    directory = Path(output_dir) / f"{kind}-{mode}-seed{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "telemetry.json").write_text(json.dumps(rows, default=_json_value, indent=2))
    (directory / "summary.json").write_text(json.dumps(summary, indent=2))
    with (directory / "diagnoses.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time", "ready", "detected", "max_score", "labels", "candidates"])
        for row in rows:
            writer.writerow([row[k] if k not in ("labels", "candidates") else json.dumps(row[k])
                             for k in ("time", "ready", "detected", "max_score", "labels", "candidates")])
    return directory
