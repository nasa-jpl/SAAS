# syssim

General-purpose graph-based dynamical system simulation with first-class fault injection. Systems are assembled from typed nodes, timestamped ports, faultable parameters, and a `NodeSystem` orchestrator.

## Installation

```bash
pip install -e .
```

Dependencies are declared in `pyproject.toml` and pulled in automatically.

## Quick Start

```python
from syssim import NodeSystem
from syssim.fault import FaultSchedule, TransformFault
from syssim.fault.utility import zero_like
from syssim.nodes.dynamics import NodeStateSpace
from syssim.nodes.source import NodeConstant
from syssim.nodes.viz import NodeScope, NodeScopeConfig


class ZeroFault(TransformFault):
	def __init__(self, *, trigger_time: float, **kwargs):
		super().__init__(schedule=FaultSchedule(start_time_s=trigger_time), **kwargs)

	def transform(self, value, *, context, target):
		return zero_like(value)


sys = NodeSystem()
u = NodeConstant(value=[1.0])
plant = NodeStateSpace(a=[[0.0]], b=[[1.0]], c=[[1.0]], x0=[0.0], sample_period=0.1)
scope = NodeScope(name="y-scope", config=NodeScopeConfig(show=True))
fault = ZeroFault(name="zero-input", trigger_time=1.0, targets=[u.o.constant_out])

sys.add_node(u)
sys.add_node(plant)
sys.add_node(scope)
sys.add_faults(fault)

u.o.constant_out >> plant.i.u
plant.o.y >> scope.i.scope

sys.simulate(t_f=2.0, dt=0.1, log_dir="runs/demo")
```

`simulate` displays a Rich progress bar by default. Pass `show_progress=False` to disable terminal progress output.

Run the examples for more complete setups: `python example/step/run.py`, `python example/step_fault/run.py`, or `python example/integrator_chain_delay/run.py`.

## Core Concepts

- **Nodes**: Units of behavior with top-level dataclass specs for inputs, outputs, parameters, and config. Nodes bind those specs through the generic `Node` base and implement `initialize`, `update`, and `finalize` hooks.
- **Ports**: `InputPort[T]` and `OutputPort[T]` carry `PortSample(value, time)`. One output can fan out to many inputs; each input can connect to one output.
- **Parameters**: `NodeParameter[T]` stores model coefficients and can be targeted by faults.
- **Faults**: Faults implement `trigger(context) -> bool` and `mutate(context) -> None`. Contexts provide read access to the full system and write access only to registered targets.
- **NodeSystem**: Holds nodes/faults, topologically orders nodes, schedules mixed update periods, supports closed-loop `simulate`, manual `step`, strict runtime type checks, and optional CSV logs.

## Defining Nodes

```python
from dataclasses import dataclass

from syssim.core import EmptySpec, InputPort, Node, NodeParameter, OutputPort, input_port, output_port, parameter

@dataclass
class GainInputs:
	u: InputPort[float] = input_port(float)


@dataclass
class GainOutputs:
	y: OutputPort[float] = output_port(float)


@dataclass
class GainParameters:
	gain: NodeParameter[float] = parameter(2.0, value_type=float)


class Gain(Node[GainInputs, GainOutputs, GainParameters, EmptySpec]):
	Inputs = GainInputs
	Outputs = GainOutputs
	Parameters = GainParameters

	def update(self, sim_time: float):
		sample = self.i.u.read()
		self.o.y.write(sample.value * self.p.gain.value, sim_time)
```

With this pattern, static analysis sees `gain.i.u`, `gain.o.y`, and `gain.p.gain` before the code runs.

`read()` always returns a timestamped `PortSample`; it can also be unpacked as `value, sample_time = self.i.u.read()`.

## Configuration

Node configuration uses dataclasses only. Each configurable node exposes a config dataclass with defaults:

```python
from syssim.nodes.viz import NodeScope, NodeScopeConfig

scope = NodeScope(
	name="scope",
	config=NodeScopeConfig(
		title="Step Response",
		xlabel="Time [s]",
		ylabel="Output",
		show=False,
		save=True,
	),
)
```

Custom nodes should define their own top-level config dataclass when they need configuration.

## Fault Definitions

Faults should be defined in the simulation that owns their semantics. The reusable typed base classes provide schedules and target transforms without forcing domain-specific fault names into the syssim API. This example forces a port to zero between 2s and 3s:

```python
from syssim.fault import FaultSchedule, TransformFault
from syssim.fault.utility import zero_like


class ZeroOutputFault(TransformFault):
	def transform(self, value, *, context, target):
		return zero_like(value)


fault = ZeroOutputFault(
	name="zero-output",
	schedule=FaultSchedule(start_time_s=2.0, duration_s=1.0, occurrence=0.8),
	targets=[plant.o.y],
)
sys.add_faults(fault)
```

## Execution Model

1. Nodes default to the simulation `dt` unless you pass `sample_period` or `sample_frequency`.
2. `NodeSystem.compile()` topologically sorts nodes from port connections. Differential nodes declare no current-step dependencies.
3. `simulate` builds a base timestep from node periods and updates only nodes due at each time.
4. Faults are evaluated each timestep. Parameter/input faults apply before node update; output faults apply after node update and propagate to connected inputs.
5. `NodeSystem.step(dt)` manually advances the system and returns every port sample as a dictionary keyed by `node.port`.

## Model-based diagnosis using constraint suspension

`syssim.diagnosis.DiagnosisSystem` owns a separate nominal graph and compares it
with commands and measurements. It reuses `Node.update()` for forward constraints
and `Node.reverse(time, outputs, inputs)` for pure inverse constraints. The latter
is supplied by `ReverseConstraintMixin`, which `Node` already inherits. An empty
mapping means that no usable inverse is available; it does not imply agreement.

This independently written implementation is inspired by MARPLE, described in
Fesq, Stephan, and McNamee, [*Modeling Power Systems for Diagnosis: How Good is Good
Enough?* (1992)](https://doi.org/10.4271/929105).

For the `Gain` class defined above, a diagnostic graph can be constructed as follows:

```python
from syssim.diagnosis import DiagnosisSystem, NumericResidual

class DiagnosticGain(Gain):
    """Reuse the simulation gain with its analytical inverse."""

    def reverse(self, sim_time, outputs, inputs):
        """Infer the input without modifying state, ports, or supplied mappings."""
        return {"u": outputs["y"] / self.p.gain.value}

diagnosis = DiagnosisSystem(max_suspended=2)
gain = diagnosis.add_node(DiagnosticGain(name="amplifier"))
gain.i.u.residual_policy = NumericResidual(atol=0.01)
gain.o.y.residual_policy = NumericResidual(atol=0.01)
diagnosis.bind_measurement("command", gain.i.u, suspendable=False)
diagnosis.bind_measurement("encoder", gain.o.y)
result = diagnosis.step(0.0, {"command": 1.0, "encoder": 2.005})
print(result.ready, result.detected, result.labels)
```

Nodes and measurement channels are independently suspendable by default; trusted
commands are not. Names must be unique across nodes and bindings. Multiple channels
can observe one port. Pass ordinary values or `PortSample` objects keyed by binding
name, with finite, strictly increasing analysis times. Missing, nonfinite, or stale
measurements appear in `result.unavailable` and reduce coverage. This version uses
synchronous frames; callers must align asynchronous telemetry before submitting it.

`result.candidates` retains inclusion-minimal explanations through `max_suspended`.
Previous explanations are tested first, but never suppress alternatives. Each
candidate lists its `suspended` and `unchecked` items; a candidate that removes all
comparisons remains unresolved. `result.residuals` includes values, timestamps,
normalized scores, and source dependencies for each comparison. A score above one
exceeds the configured tolerance. `no_explanation=True` means the inconsistency
could not be explained within the configured search bound.

| Label | Meaning within the configured model and search bound |
| --- | --- |
| Consistent | Independently checked and excluded from the surviving explanations. |
| Isolated | Required by every surviving explanation, with at least one fully checked explanation. |
| Unresolved | Ambiguous, insufficiently observed, not initialized, or unexplained within the bound. |

The single-gain graph above cannot distinguish a model fault from an encoder fault
without more evidence. The examples use redundant observations to demonstrate
isolation. These labels are conditional model conclusions, not calibrated fault
probabilities or guarantees of physical health.

### Residual policies

Both `input_port(..., residual=policy)` and `output_port(..., residual=policy)` accept
a pure callable returning `Residual(value, score)`. Policies can also be assigned to
`port.residual_policy` before initialization. Connected ports represent one signal
and must share the same explicitly configured policy; a policy on an input alone
also applies to that connected signal. Custom policies can wrap angular differences
or compare other structured payloads without changing the engine.

Numeric scores use the maximum elementwise value of
`abs(a-b) / (atol + rtol * max(abs(a), abs(b)))`, without broadcasting mismatched
payload shapes. The defaults are `atol=1e-6`, `rtol=0`; categorical data use equality.
Set tolerances in each signal's physical units, accounting for model mismatch,
measurement noise, and inverse amplification. The engine does not learn tolerances
or propagate a statistical covariance through nonlinear constraints.

### Differential state

Differential diagnostic models inherit both `DiagnosisStateMixin` and
`NodeDifferential`. The [stateful example](example/diagnosis/common.py) shows the
complete implementation. Its lifecycle hooks are:

- `initialize_diagnosis(time, state=None)` accepts explicitly trusted state or starts warm-up; override it to align any model-specific integration clocks.
- `prepare_diagnosis(time, inputs, outputs)` consumes available independent telemetry and returns true when state is ready. Startup telemetry is assumed healthy. Diagnosis begins on the next usable frame.
- `capture_diagnosis_state()` and `restore_diagnosis_state(snapshot)` preserve all ordinary runtime attributes by default, including integration clocks, RNG state, and inverse history. Override both for custom state storage.
- `diagnosis_input_time(time)` identifies the previous held-input frame by default. An inverse returning a previous input must return a `PortSample` with that timestamp.
- `commit_diagnosis_history(time, inputs, outputs)` runs exactly once per ordinary model advancement. Overrides can retain additional model-specific history or implement an explicit measurement-correction policy.

Use `initialize(time=0.0, initial_states={"plant": initial_state})` for trusted state,
then submit the time-zero frame to seed input history. Without supplied state, the
warm-up hook must establish readiness. Required integration input loss invalidates
readiness and starts a new warm-up window. `reset()` restores construction-time
runtime and clears measurement/diagnosis history.

Every speculative forward or reverse evaluation restores runtime, parameters, and
ports. Only the ordinary unsuspended prediction commits model state, so trial order
cannot alter integration. Model ports expose that committed prediction, including
held-input timestamps. Configuration, topology, global state, and external I/O
must remain unchanged during model calculations. The engine retains one previous
frame for timestamped inverse comparisons; it does not replay historical faults.
Algebraic cycles are rejected, while differential state can break feedback cycles.
Persistent state error may remain after a physical fault clears; no automatic
reinitialization to simulator truth is performed.

### Diagnosis examples

From the workspace root, run these commands in the `saas` environment:

```bash
python syssim/example/diagnosis/invertible.py
python syssim/example/diagnosis/noninvertible.py
python syssim/example/diagnosis/stateful.py --initialization warmup
python syssim/example/diagnosis/stateful.py --initialization known
```

The first example isolates algebraic branch and readout faults, including two
simultaneous faults. The second preserves a physical reflection ambiguity with
scalar ranges. The third diagnoses a first-order differential model and checks
state/history agreement against a second engine with reversed node registration
and cached explanations disabled. Each runs 20 seconds at a 0.1-second step, using
noise and simulator/model mismatch, and prints Rich diagnostic transitions.

Use `--seed 0`, `1`, or `2` to reproduce the validation cases. Each command saves
`summary.json`, `telemetry.json`, and `diagnoses.csv` beneath
`/mnt/data1/saas-workdir/reports/constraint-suspension`, or the supplied `--output-dir`.
The acceptance gates check fault intervals and healthy intervals separately; the
stateful case allows the recovery transient to settle before requiring clear residuals.

## CSV Logs

Pass `log_dir` to `simulate` to write `values.csv` and `faults.csv`:

```python
sys.simulate(t_f=5.0, dt=0.1, log_dir="runs/clean")
```

`values.csv` records port and parameter values. `faults.csv` records enabled, triggered, active, target, and start/end event state.

## Visualization

`NodeScope` records a single input over time and plots it with matplotlib. Configure labels, title, legend, `show`, and `save` with `NodeScopeConfig`. Figures can be saved under the simulation output directory.

## Contributing

- Keep docstrings concise and use NumPy/SciPy style where useful.
- Prefer pure Python types and NumPy arrays for port payloads.
- Add small, focused example scripts under `example/` when introducing new nodes or faults.

## License

See [LICENSE](../LICENSE).
