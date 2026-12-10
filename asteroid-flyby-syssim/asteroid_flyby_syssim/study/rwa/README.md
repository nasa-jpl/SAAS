# Bounded RWA thermal-cascade study

This is a fast, one-axis/two-wheel research experiment. A temporary heat fault can
leave persistent bearing drag after measured housing temperature recovers. The
decision at 120 s keeps the primary or transfers to the backup, with a real 0.5 s
drive interruption. The plant conserves body-plus-rotor angular momentum, including
unpowered coasting. These accelerated thermal/degradation constants illustrate a
mechanism; they are not validated wheel lifetime or Rosetta models.

Run from the workspace in the `saas` environment. Scallop is required for this
optional study (`asteroid-flyby-syssim[study]`); the initial runs use Scallopy 0.2.5.

```sh
conda run --no-capture-output -n saas python -B -m asteroid_flyby_syssim.study.rwa demo
conda run --no-capture-output -n saas python -B -m asteroid_flyby_syssim.study.rwa feasibility --smoke
conda run --no-capture-output -n saas python -B -m asteroid_flyby_syssim.study.rwa feasibility --seed 2026
```

`--output-dir` selects a new run directory; the default is under
`/mnt/data1/saas-workdir/reports/rwa-study`. CPU execution with one Torch thread is
the default. `--device cuda:0` is available, but this small recurrent model need not
benefit from GPU execution. `StudyConfig`, `simulate_batch` and `run_feasibility`
also provide a direct Python interface. The smoke preset changes sample counts and
optimization budget, preserving the physical task.

## Reading the code

- `simulation.py` defines the scenario, fixed configuration, independent episode
  draws, noisy telemetry and paired candidate actions. The syssim node is in
  `nodes/rwa/thermal_pair.py`; real fault targets are in `faults/rwa_study.py`.
- `diagnosis.py` builds a separate nominal graph using canonical syssim
  model-based diagnosis using constraint suspension, inspired by MARPLE (Fesq,
  Stephan & McNamee, 1992; [doi:10.4271/929105](https://doi.org/10.4271/929105)).
  A housing-temperature approximation avoids exhaustively modeling bearing-fluid
  state. A+ is documented as an optional thermal-observer extension, with no
  implementation or evaluation in this study.
- `logic.py` contains the annotated Scallop rules and a small finite-trace outcome
  monitor. Online temporal reasoning uses Boolean facts; differentiable action
  selection attaches each exclusive neural hypothesis exactly once.
- `learning.py` trains one fixed 16-unit GRU through arm C's recovery rules. B and C
  reuse its predictions. No physical latent labels or architecture comparisons are
  used. The loss rewards successful actions, then the successful action requiring
  the fewest transfers.
- `experiment.py` runs the physical gate, training/validation, held-out evaluation
  and reporting. Tests live in `tests/test_rwa_study.py`.

## Measurements and time

The plant advances in 0.1 s intervals; telemetry at integer t summarizes the state
at t. Commands and current at t belong to the just-completed interval. Named mean
channels summarize (t−1,t], and tick zero has no interval mean. Rotor speed is
relative to the body, so the momentum balance uses J times speed plus body rate.
Attitude and rate are radians and radians/s; current is A, torque Nm, temperature C.
Candidates share the same noisy prefix through 120 s; the first action-dependent
state occurs afterward. The ideal fast controller uses plant angle/rate, while
diagnosis and learning see only the noisy observation array. This v1 omits motor
self-heating, sensor faults and external torques.

Thermal and wheel constraints have trusted nonsuspendable sensor bindings. Residual
scales are fit on training data only: mechanically healthy episodes include brief,
recovered heat pulses; thermal-cooling calibration uses nominal episodes because
the pulse itself is a thermal fault. Mechanical health requires informative wheel
motion. Initial missing evidence is unresolved, and quiet samples cannot erase a
confirmed impairment. Three consecutive informative consistent samples plus ten
fresh cool samples requalify a wheel.

## Shared policy and finite-trace task

A supplies model facts and marks learned evidence unavailable. B supplies both
sources. C marks model evidence unavailable and supplies the same learned facts
as B. Confirmed model impairment or learned risk requests transfer; model
consistency does not veto learned risk. Unresolved model evidence without learned
evidence conservatively requests transfer. An unavailable backup or inhibited
reconfiguration prevents transfer. Equal support keeps the current configuration.
These routes condition on deterministic MBD status; they do not multiply two
correlated uncertain probabilities.

A hot-then-cooled prefix is temporal context, not a damage label. All candidate
outcomes require a complete 120–180 s trajectory. Error must stay below 10 degrees
and wheel speed below 120 rad/s throughout, and there must be a point no later than
130 s after which error stays below 1 degree through the end. Empty or truncated
horizons are rejected. Tests enumerate short traces to check the closed F/G
semantics and separately check temporal order and missing-sample handling.

## Feasibility protocol and products

The default uses 256 training, 128 validation and 128 test episodes, balanced over
damaging heat, recovered heat, local friction and nominal behavior. Parameters,
noise and pulse times vary within declared ranges. Separate 64-episode stress
sets test longer bearing lag and two-pulse exposure. Three GRU initialization
seeds share datasets. Training runs for at most 300 updates or 60 s per seed.
Normalization and residual envelopes use training only; checkpoints, residual
factors and action thresholds use validation only. Neither candidate succeeding
is a physical gate failure that stops training rather than removing the episode.

`REPORT.md` links trajectory and learning/calibration plots. `config.json`,
`calibration.json`, `physical_gate.json` and `results.json` record the full design,
selected operating points and results. NPZ files contain sensor trajectories,
separately named simulator truth/parameters, action outcomes, residuals, temporal
facts and per-arm decisions. GRU checkpoints and learning traces are saved per
seed. Artifacts include Wilson intervals, paired bootstrap cost differences,
per-family results, physical margins, inference timing and descriptive threshold
curves at comparable false-transfer rates. The learned head is evaluated at 120 s;
historical MBD confirmation times are distinct from this fixed decision time.

Risk calibration uses actual primary-task failure, not hidden damage. Recovery
support is not a survival probability. Strong A performance is a valid result:
this initial domain may demonstrate no incremental benefit from learned evidence.
Because all arms use Scallop and the GRU architecture is fixed, neither a Scallop
benefit nor a GRU-specific benefit is isolated here.

## Speed-dependent cascade extension

The optional `speed_activated` regime expresses latent thermal damage only when
rolling speed exceeds a lubricant-supply threshold. It multiplies the damage-related
drag by `z²/(1+z²)`, with `z=max((abs(speed)-starvation_speed)/8,0)`. Thresholds vary
over 50–60 rad/s between episodes. Exercise stays below that range; the task can
enter it. The node consults physical speed and damage, with no dependence on fault
family or decision time. The unchanged MBD can therefore diagnose current mechanical
consistency while learned historical evidence forecasts a loss of task capability.

[Fischer et al. (2019)](https://doi.org/10.3390/lubricants7020019) motivate the
rolling-frequency/replenishment relationship. The law, activation speeds and
thermal cascade are engineered surrogates, not calibrated bearing physics.
[ITERATIONS.md](ITERATIONS.md) records the initial negative result, both development
iterations, their acceptance criteria, and the stronger task's scope.

```sh
conda run --no-capture-output -n saas python -B -m asteroid_flyby_syssim.study.rwa feasibility \
  --friction-regime speed_activated --task-amplitude .18 --seed 20261914
conda run --no-capture-output -n saas python -B -m asteroid_flyby_syssim.study.rwa.confirm \
  /path/to/completed/run /path/to/new/confirmation --seed 88031 --episodes 256
```

The 0.18 rad coefficient gives a 0.36 rad peak in `A*(1-cos(w*t))`; it changes
only the planned task after 120 s. Confirmation reuses saved training normalization,
GRU weights and validation thresholds without fitting to the fresh episodes.
The original `persistent` regime and 0.15 rad task remain the defaults.
