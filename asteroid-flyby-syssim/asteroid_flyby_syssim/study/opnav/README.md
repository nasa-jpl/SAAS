# Continuous optical-navigation recovery

The study chooses one floating detector placement, then tracks the asteroid
through eight acquisitions with causal navigation feedback and bounded search.
It compares integrated bearing accuracy at matched encounter reliability. The
[study plan](STUDY_PLAN.md) defines the shared numerical optimizer, evidence
models, matched supervision and frozen scientific gates.

```sh
conda run --no-capture-output -n saas python -B -m \
  asteroid_flyby_syssim.study.opnav.experiment --stage all
```

Outputs go to `/mnt/data1/saas-workdir/reports/opnav-continuous-tracking`.
`--stage development` runs the 16-group implementation and neural checks;
`--stage pilot` adds the frozen 128-group physics comparison. `--stage all` runs
the sample/annotation campaign only if all physics gates pass. Use `--output` for
a fresh run. Completed compatible datasets and physical policy evaluations resume
from disk. The optional `study` dependency group supplies Scallop and Markdown.

`simulation.py` constructs the syssim graph and keeps inference observations
separate from offline truth and outcomes. `nodes/imaging/tracking.py` implements
the physical pointing/filter feedback. `optimizer.py` contains the common Sobol
and compass search; `recovery.py` contains the executor and conditional forecast.
`logic.py` explains each Scallop rule. `diagnosis.py` uses canonical constraint
suspension, and `learning.py` keeps matched losses and annotation budgets explicit.
`experiment.py` gates the campaign; `replay.py` audits rendered outcomes and actual
predicate interventions. All healthy/damaged variants and counterfactuals remain
in their originating independent group. Old fixed-action caches are rejected.

The [Markdown report](/mnt/data1/saas-workdir/reports/opnav-continuous-tracking/REPORT.md)
and [standalone HTML](/mnt/data1/saas-workdir/reports/opnav-continuous-tracking/REPORT.html)
contain numerical results, rendered failures, rule witnesses and interventions.
Failed scientific gates remain results. The 40-update development check is not a
sample-efficiency result. Rebuild the report from saved results without rendering:

```sh
conda run -n saas python -B -c 'import json; from pathlib import Path; from asteroid_flyby_syssim.study.opnav.report import write_report; p=Path("/mnt/data1/saas-workdir/reports/opnav-continuous-tracking"); write_report(p, json.loads((p/"results.json").read_text()))'
```

The independent renderer validation and original asset support below remain
available.

## Run the validation

```bash
conda run --no-capture-output -n saas python -B -m \
  asteroid_flyby_syssim.study.opnav.render_validation \
  --output /mnt/data1/saas-workdir/reports/opnav-rendering/my-run \
  --variant cuda_ad_rgb
```

Use `llvm_ad_rgb` for CPU rendering. Different Mitsuba variants run in separate
processes. The report contains eight image conditions and a 16-frame sequence
for each body, six motion-reference comparisons, starfield checks, metrics,
linear image arrays and reproduction metadata. A failed numerical gate gives
a nonzero exit code while retaining the report.

The custom shutter is compared with 32- and 64-time averages of the **standard
perspective sensor**, refining the reference when necessary. Acceptance requires
reference convergence within 1% flux and 0.1 pixel, followed by custom/reference
agreement within 2% flux and 0.2 pixel. These checks precede detector noise and
display mapping; rendering noise and detector noise have separate seeds.

## Bodies and appearance

The renderer validation covers Ceres, Vesta and Eros. The continuous study uses
Ceres/Vesta for its physics pilot, Ceres training/validation and separate Ceres
and Eros evaluation panels.
No geometry is randomized or deformed. Named assets use the existing degree-180
pyshtools shape expansion sampled at 15000 Fibonacci directions. That is a
numerical tessellation of the named model, not a new procedural body. All frames
and alternative mesh representations of one body belong to the same partition.

`CameraConfig.shape_model_path` also accepts PDS Thomas `.tab` plates and Mitsuba
`.ply`/`.obj` meshes. PDS Thomas coordinates are kilometres with zero-based face
indices; indexed Gaskell tables have explicit one-based vertex and plate IDs.
PLY/OBJ use explicit `shape_units='m'` or `'km'`. The renderer retains connectivity
and concavities, and records source and geometry hashes. Named models retain their
native dataset axes; pole and initial orientation are explicit scenario choices.

`albedo_contrast` changes seeded body-fixed surface appearance without moving any
vertices. The uniform control sets it to zero. `texture_path` accepts a reflectance
texture when the supplied mesh has UV coordinates. Initial surfaces are diffuse;
these synthetic albedo fields are not calibrated asteroid maps.

## Camera interface

```python
from asteroid_flyby_syssim.nodes.imaging.camera import CameraConfig, MitsubaCamera
from asteroid_flyby_syssim.nodes.imaging.opnav import ClassicalOpNav

config = CameraConfig(width=256, height=192, fov_deg=2., exposure_s=.005)
camera = MitsubaCamera('Eros', config)
frame, truth = camera.expose(
    position=[-2e6, 0, 0], q_wxyz=[1, 0, 0, 0],
    velocity=[0, 0, 0], angular_velocity=[0, 0, .02],
    sun_direction=[-1, 1, 0], time_s=2.,
)
processor = ClassicalOpNav(config.calibration())
```

Positions and velocities are inertial relative to the asteroid origin, in metres
and metres/second. Attitude is a scalar-first body-to-inertial quaternion; angular
velocity is in the camera/body frame, in radians/second. The node is
`NodeAsteroidCamera`; its ports use `position`, `velocity`, `q`, `w`,
`sun_direction_i`, and optional commanded `exposure_s`, `window`, `acquire` and `shutter_open`.
Omitted acquisition/shutter inputs preserve the always-acquiring open-shutter
behavior. Camera parameters `dark_current_map_e_s` and `photosensitivity_map`
supply spatial detector response before noise; a closed shutter bypasses scene
rendering while retaining ordinary dark/read noise.

State inputs describe exposure end. The node reconstructs opening pose under a
constant-velocity/rate assumption. Standalone `render_exposure(start, end, ... )`
accepts explicit 4×4 camera-to-inertial transforms in metres; `camera_pose()`
constructs them from the spacecraft convention. The scene's asteroid pose is
evaluated at the midpoint and held fixed during that render. Two-point SLERP
takes the shortest rotation, so exposures containing turns of 180° or more are
outside this trajectory model.

The published image retains syssim's +X boresight, +Y image-right and +Z image-up
convention. Mitsuba uses different image axes, so radiance and truth buffers share
an explicit horizontal flip. Pixel coordinates are zero-based pixel centers;
readout rectangles are half-open `(x0, y0, x1, y1)`. Square pixels are required,
but film dimensions and principal point may be asymmetric.

`ImageFrame` contains only exposure-end time, duration, a read-only electron image
and readout bounds, plus `shutter_open`. Closed frames feed calibration and
are ignored by the classical navigation processor. OpNav timestamps its bearing at exposure midpoint. Its
spherical phase correction deliberately receives no true mesh or albedo map.
`ImageTruth` separately contains midpoint intersections/depth/normals and
exposure-averaged occupancy. Off-frame coverage uses an expanded geometric film;
`smear_pixels` summarizes projected vertex displacement, not a calibrated
navigation-validity threshold. Former wheel-jitter attribution and contrast
science scores remain unavailable.

## Custom Mitsuba sensor

Mitsuba 3.9.1 has no animated scene transforms. Its standard perspective class is
final, so `moving_perspective` derives from `mi.Sensor` and delegates projection,
clipping and wavelength sampling to an ordinary perspective sensor. It transforms
each primary ray and all its differentials at the integrator's sampled time.
The path integrator is unchanged. The base aperture remains a pinhole.

Python registration must precede either Python or XML loading:

```python
import mitsuba as mi
from asteroid_flyby_syssim.nodes.imaging.motion_sensor import register_sensors

mi.set_variant('llvm_ad_rgb')
register_sensors()
sensor = mi.load_dict({
    'type': 'moving_perspective',
    'fov': 2.,
    'shutter_open': 0.,
    'shutter_open_time': .05,
    'to_world_start': mi.ScalarTransform4f(),
    'to_world_end': mi.ScalarTransform4f.rotate([0, 1, 0], .1),
    'film': {'type': 'hdrfilm', 'width': 256, 'height': 192},
})
```

```xml
<sensor type="moving_perspective" version="3.0.0">
    <float name="fov" value="2"/>
    <float name="shutter_open" value="0"/>
    <float name="shutter_open_time" value="0.05"/>
    <transform name="to_world_start"><translate x="0"/></transform>
    <transform name="to_world_end"><rotate y="1" angle="0.1"/></transform>
    <film type="hdrfilm">
        <integer name="width" value="256"/>
        <integer name="height" value="192"/>
    </film>
</sensor>
```

Plugin transforms use Mitsuba axes and scene units. `MitsubaCamera` handles SI
scaling and spacecraft-axis conversion. The wrapper uses a local shutter clock
to avoid losing short-exposure precision at large absolute simulation times.
Changing an exposure's control poses means constructing its sensor; no animated
geometry or differentiable pose optimization is provided.

The uploaded starfield emitter and its sampling distribution persist across
frames; changing the map file or its flux scale invalidates that cache. Each
exposure builds one mesh scene shared by radiance, shutter occupancy, midpoint
intersections and expanded-film coverage. The next exposure builds a fresh
scene, so spin, surface appearance and illumination changes take effect normally.
When passing `scene=` to the standalone rendering helpers, supply a scene with
the intended exposure's geometry and illumination; the explicit camera pose is
still applied independently.

## Radiometry and boundaries

The Sun supplies band-integrated irradiance; diffuse reflectance enters the
BSDF once. Mean RGB radiance is treated as a neutral, equivalent narrow band,
then converted using aperture area, pixel etendue, throughput, photon energy and
exposure. This is a declared instrument approximation, not spectral calibration
of coloured surfaces. PSF, shot/read noise, full well and readout follow; display
gamma never enters OpNav. Digital readout faults modify the frame packet;
`DetectorFailedRegionFault` instead changes photoresponse before noise.

The Hipparcos background is regenerated as linear EXR, with magnitude-derived
flux and texel solid-angle normalization. Its 4096×2048 map has a finite angular
resolution of 0.0879° longitude per texel; it is unsuitable for precision
star-tracker validation. A magnitude-zero star's band flux is configurable and
explicitly assumed. Stars, surface appearance and illumination remain fixed
during a shutter, so camera motion alone generates the trails.

Lens flare/optical ghosting, moving-geometry blur, calibrated reflectance and
feature tracking are later extensions. The bounded study above adds navigation
recovery and learning. This renderer is a data-generation model; its existence does not
establish a diagnostic model of when an image-derived observation is reliable.

Implementation references: [Mitsuba perspective sensor](https://github.com/mitsuba-renderer/mitsuba3/blob/v3.9.1/src/sensors/perspective.cpp),
[shutter sampling](https://github.com/mitsuba-renderer/mitsuba3/blob/v3.9.1/src/render/integrator.cpp),
and [mesh-attribute textures](https://mitsuba.readthedocs.io/en/stable/src/generated/plugins_textures.html#mesh-attribute-texture-mesh-attribute).
