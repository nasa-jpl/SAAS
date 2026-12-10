# Spacecraft subsystem models and asteroid flyby

This package retains reusable spacecraft physics and a runnable full flyby as a
baseline for later integration. The next research work is the bounded RWA and
imaging studies in [RESEARCH_PLAN.md](RESEARCH_PLAN.md), informed by the
[supply/load proof of concept](../nsp-fdir-study/initial_study.ipynb).
The [bounded RWA study](asteroid_flyby_syssim/study/rwa/README.md) now provides a
one-axis thermal-cascade simulation, canonical constraint-suspension baseline,
shared temporal Scallop recovery rules and a fixed-GRU feasibility experiment.
The [optical-navigation study](asteroid_flyby_syssim/study/opnav/README.md) uses
Mitsuba imagery and graded detector faults to compare conventional MBD,
direct continuous values, and supervised/NSP measurement evidence for continuous
detector placement with closed-loop tracking and bounded reacquisition. A physics pilot gates the sample-efficiency campaign.
Its renderer validation also covers real-body imagery and camera motion blur.

The former package-local diagnosis, learned DI/SAC, action forecasting, and
Scallop recovery executive have been removed, together with their campaign and
policy tests. The new RWA study uses the canonical
[syssim implementation](../syssim/README.md#model-based-diagnosis-using-constraint-suspension)
for model-based diagnosis using constraint suspension.
The retained flyby follows its nominal command sequence and applies no automatic
fault isolation or recovery; injected faults remain active according to their
physical schedules.

## Reusable nodes

Import directly from the subsystem modules; the former flat `nodes.*` modules
and umbrella node exports have been replaced by these paths. Importing an RWA
model does not load the flyby graph, gravity datasets, or renderer.

| Subpackage under `asteroid_flyby_syssim.nodes` | Contents |
| --- | --- |
| `rwa` | Wheel drives, friction and motor lag, torque allocation, encoders, momentum estimation and optional encoder reconstruction. `ReactionWheelConfig` is in `rwa.reaction_wheel`. |
| `attitude` | Rigid-body dynamics, control, gyroscope, star tracker, attitude estimation, guidance and rate-limited pointing routing. |
| `imaging` | Mitsuba image formation, camera motion blur, measured detector packets and classical optical navigation. |
| `resources` | Wheel electrothermal physics, housekeeping and EPS telemetry, solar sensing, battery/load models and Sun-pointing support. |
| `environment` | Asteroid gravity, translational dynamics and uncertain ground navigation. |
| `mission` | Estimated and true mission phase, nominal sequence, science scoring, data storage and communications. |
| `visualization` | Animation, image/video collection and physical telemetry recording. |

`nodes.common` holds shared tensor and geometry helpers. For example:

```python
from asteroid_flyby_syssim.nodes.rwa.reaction_wheel import (
    NodeReactionWheel, ReactionWheelConfig,
)
from asteroid_flyby_syssim.nodes.resources.power_thermal import (
    NodeWheelElectroThermal, WheelElectroThermalConfig,
)
from asteroid_flyby_syssim.nodes.imaging.camera import (
    NodeAsteroidCamera, CameraConfig,
)
```

## Run the physical flyby

Use the workspace `saas` conda environment. The CLI uses a ten-hour rotating-Eros
flyby at a 4000-km closest approach and 1-km/s asymptotic speed. Classical optical
navigation drives fine pointing; measured wheel and resource telemetry feed the
five-phase nominal sequence. `scenario.py` owns this configuration and seeding.

```bash
conda run --no-capture-output -n saas syssim-asteroid-flyby --help
conda run --no-capture-output -n saas syssim-asteroid-flyby --run.output.run-name nominal
conda run --no-capture-output -n saas syssim-asteroid-flyby \
  --run.output.run-name encoder-fault \
  --fault-scenario wheel_encoder_bias \
  --fault-parameters.start-true-anomaly-deg -15
```

Fault onset uses true anomaly. Outputs default to
`/mnt/data1/saas-workdir/reports/<run-name>/`: physical telemetry, pointing/wheel/
resource plots, fault history, metrics and a configuration/provenance manifest.
Metrics and manifests now use schema version 4. Telemetry records `command_mode`
in place of `recovery_mode`; diagnosis fields and recovery metrics are absent.

Video export and trajectory animation are opt-in with
`--run.output.render-video` and `--run.output.trajectory-animation`.
Optical navigation now consumes Mitsuba-rendered measurements even when video
export is disabled. The optional video camera uses the same implementation.

The Eros scenario requires the unmodified PDS Thomas MSI plate model
`eros_2001012_001708.tab`, normally at:

```text
/mnt/data1/saas-workdir/reports/nsp_vision_2026-09-08/assets/pds_eros_thomas/eros_2001012_001708.tab
```

Restore it from the [PDS Eros archive](https://sbnarchive.psi.edu/pds3/near/NEAR_A_MSI_5_EROS_SHAPE_MODELS_V1_0/)
or set `--run.optical.shape-model-path` to its local path. The CLI rejects a
missing shape asset rather than silently changing the modeled geometry.

## Measurement and validation boundaries

Control and navigation consume sensor measurements, instrument calibration,
ground estimates and commands. Hidden mesh/spin parameters, physical wheel
state and image truth remain on the plant/scoring side. Science scoring uses
explicit coverage, smear, SNR and saturation requirements; it is a mission
surrogate, not flight-calibrated yield. The former wheel-jitter attribution and
motion-contrast score are unavailable for this renderer; they are not assigned
perfect quality. Essential-bus power loss terminates the
physical simulation, independently of any future diagnosis or recovery policy.

The retained tests cover physical invariants, sensor/fault boundaries, image
formation and timing, nominal command routing and run artifacts. To run them
with products outside the source checkout:

```bash
conda run --no-capture-output -n saas python -B -m pytest \
  asteroid-flyby-syssim/tests -q -p no:cacheprovider \
  --basetemp=/mnt/data1/saas-workdir/flyby-tests
```
