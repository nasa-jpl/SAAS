# Continuous optical-navigation recovery

Test whether learned measurement-quality evidence, composed through Scallop,
provides better bearing accuracy with fewer training encounters or semantic
annotations. Select one continuous detector placement per encounter. Every method
shares pointing control, reacquisition, planning constraints and numerical search;
the contested MBD capability is its approximate image-to-navigation-quality model.
[Pill and de Kleer (DX 2024)](https://doi.org/10.4230/OASIcs.DX.2024.6), §§3.1,
3.4, 3.5, 3.12–3.14 motivate functional loss, partial degradation, approximate
models and scarce fault data. NSP superiority is an experimental question.

## Physical graph and measurements

```text
FlybyTrajectory ------------------------> AsteroidCamera ---> TrackingOpNav
                                               ^                    |
RecoveryExecutive ---> TrackingPointing --------+                    v
        ^                     ^                              TrackingFilter
        +---------------------+------- previous-tick estimate ------+

Initial science + dark images + independent prior/attitude
        -> MBD / registered consistency / learned quality field
        -> shared continuous optimizer -> one latched placement
```

Use actual Ceres, Vesta and Eros mesh scales, the existing Mitsuba camera, detector
noise and exposure motion. A prescribed straight-line flyby has closest distance
`mesh_radius × focal_pixels / peak_radius_pixels`, speed 10 km/s and time scale
`distance / speed`. The remaining interval is half that time scale, divided into
eight acquisitions. This preserves physical rates when transferring between body
sizes. There is no orbit propagation, wheel model or six-degree-of-freedom plant.

A common preamble collects science frames at 0.1, 1.1 and 2.1 s and five closed
shutter frames at 2.2–2.6 s. The placement decision occurs at 2.7 s. The explicitly
assumed shutter consumes the same time for every method. Uncertain onboard
trajectory parameters provide the independent pre-update bearing prior and
footprint forecast; body identity and true trajectory are not inference inputs.

Keep the two existing syssim scheduled detector faults: excess dark electron
generation before shot/read noise, and reduced incident-photon response with
ordinary dark/read noise. Severity varies continuously within three strata;
12/28/44-pixel patches can span several cells of the common 6×6 evidence grid.
Patch location, angular extent, prior uncertainty and slew authority vary by scene.
Dark calibration can identify sufficiently strong high dark current; it cannot
establish healthy photosensitivity. These are simplified radiation-damage
surrogates, with detector provenance retained in `faults/detector.py`.

`TrackingPointing` follows the previous navigation packet with a finite angular
rate and 0.25 s settling after a placement change. The four-state residual filter
estimates bearing and rate about the uncertain ephemeris. A biased image can
move the subsequent camera attitude and target footprint. Every method uses the
same prediction-based blob association, calibration-derived hot-pixel mask,
3 mrad normal innovation gate, freshness and saturation checks. A false accepted
artifact is separately detected using truth only during outcome evaluation.

After two missed acquisitions, the executive searches predicted center, then
±half a field horizontally and vertically. A first good search image holds that
location; two consecutive good detections restore tracking. Five attempts without
confirmation exhaust recovery. Search uses a wider innovation gate and inflated
uncertainty. The placement is not replanned; this bounded response is common to
all policies. Exhaustion or missing the final two genuine observations loses the
imaging encounter, while ordinary attitude control remains operational.

## Continuous objective and shared optimizer

Primary error is the time integral of squared true bearing error after the decision,
divided by elapsed time and `(1 mrad)²`. Retention requires accepted genuine
asteroid observations in both final-quarter slots. It is reported separately from
accuracy; maintaining image lock does not imply a useful bearing estimate.

All numerical evidence models return expected integrated error, encounter-loss
risk, commanded reconfiguration/search travel in FOV units and unavailable-slot
fraction. Ordinary target-following travel is excluded from the small recovery
penalty. The objective is error + 0.05 × recovery travel + 0.10 × unavailability.

`optimize_placement(observations, evidence_model, config)` operates on floating
`(u,v)` detector coordinates:

1. Evaluate 64 seeded scrambled Sobol points, current placement and detector
   center. Cache duplicate coordinates; all methods receive identical points.
2. Refine the best four starts round-robin using eight compass directions. Begin
   with width/8 steps and halve a start's step after a non-improving sweep.
3. Stop at 0.25-pixel step resolution or 256 unique queries, including initialization.
   Break ties by smaller move from the incumbent, then detector coordinates.
4. Rank hard footprint containment first, then encounter-loss admissibility
   (default 5%), then the common continuous objective. If no feasible point meets
   the risk limit, use the lowest-risk feasible point. If none fits, enter the
   common bounded search instead of silently authorizing an infeasible placement.

The cheap forecast enumerates all 256 accepted/missed eight-slot histories. It
propagates signed persistent bias and covariance through the filter and estimated
camera feedback. Conditional acquisition probability includes dropout, visibility,
innovation and reserved slew/settling time. Full-history probability uses each
prefix's state; acquisitions are not assumed independent. Gaussian propagation
and uniform-footprint classical quality models are approximations whose adequacy
is tested against rendered outcomes. The optimizer never calls Mitsuba or reads
future images, truth masks, healthy partners or outcome tables.

## Rules and inference boundary

`logic.py` explains every Scallop rule beside its implementation. The initial
`state` rule begins in tracking; the recursive transition joins measured-capability
outcomes with the common search state machine. `step` counts only the final two
slots. `complete` requires both observations and a non-exhausted executive. The
weighted `retained` join sums mutually exclusive histories proved complete, with
each history weight attached once. Actual state witnesses are exported. Exhaustive
procedural/Scallop parity and a numerical gradient check validate these semantics.
This is bounded finite-trace reasoning, not general LTL synthesis.

`Observations` contains only measured images, measured crops/extent/centroids,
dark statistics, attitude discrepancy, prior innovations/covariance and onboard
geometry/timing predictions. The dataclass is the inference boundary. `Dataset`
separately stores true response labels, future measurements and counterfactual
outcomes; all versions of a scene remain one independent group.

Canonical `syssim.diagnosis` checks vector dark-response, bearing and pointing
relations, retaining regional residuals and coverage. Dark isolation needs three
of five calibration contradictions. A stronger classical arm adds measured-image
registration with photon/read-noise bounds and a 15% photometric allowance.
Unknown/unilluminated regions are never certified healthy by a normal dark test.

## Matched comparisons and training

Compare retain, blind continuous optimization, canonical MBD, registered MBD and
MBD-else-blind. They share the actual controller and the same planning constraints.
An offline informed-field probe receives true response plus healthy photometry;
a best-tested physical reference chooses among a common 32-Sobol bank, current,
center and deployed policy positions. Neither is an inference baseline or a claim
of a global optimum. A separate 16-Sobol bank plus current/center supplies training
outcomes. Each counterfactual is a complete independently initialized rollout.

The direct value CNN, supervised evidence and NSP use the same 16/32-channel
encoder. Inputs retain three science frames, mean dark image, measured crops,
detector coordinates, absolute brightness and common MBD/onboard context. A local
continuous query head predicts signed two-axis bias, Cholesky covariance and
dropout. Auxiliary heads predict detector response and continuous error/loss.
The response head is an annotation aid, not a causal explanation of the planner.

Every method receives counterfactual error/loss labels. Budgeted annotated groups
add Gaussian bias/covariance likelihood, dropout cross-entropy and covered-response
Huber loss, weighted 0.2. There is no fully annotated warm start. NSP additionally
minimizes expected rendered recovery regret through the differentiable Scallop
history join; the renderer and derivative-free search remain outside autodiff.
Direct and supervised models share a supervised training trajectory and select
checkpoints for their respective deployed decision mechanisms. Validation outcomes
select checkpoints and risk operating points under the same 5% realized-loss target.

## Frozen feasibility gates and learning campaign

First use 16 paired development groups for implementation checks and illustrative
failures, including a 40-update neural check. Freeze the protocol before rendering
128 confirmatory Ceres/Vesta groups with seed 61093. Every group has healthy and
damaged versions; body and fault type are balanced. Keep all hard episodes.
The learning campaign requires all of:

- Best-tested encounter retention at least 95%, and at least one conventional
  control with loss no greater than 5%.
- Informed-field loss at most 5%, no more than two percentage points above the
  strongest reliability-qualified conventional control.
- At least 20% lower informed-field mean integrated error than that control.
- Predictor-selected error within 10% of best-tested error, with loss no more
  than two percentage points above that reference.

A failed gate stops the campaign and remains a scientific result. It does not
justify changing seeds, factors or thresholds until NSP wins. A development
training check exercises the implementation but cannot establish sample efficiency.

After passing, sweep 32/64/128/256/512 nested Ceres training groups with 16 annotated
groups, then 0/8/32/128/512 annotated groups at 512 episodes. Match seeds 11/22/33,
minibatches, initial encoders and a 1,600-update ceiling. Use 256 Ceres validation
groups and three 512-group test panels: ordinary Ceres, held factor combinations,
and Eros appearance transfer. A modular factor split preserves familiar marginal
levels while holding complete combinations out of training and validation.

Report continuous accuracy against training and annotation counts at matched
reliability, with group-bootstrap intervals and seed spread. Count independent
groups, healthy/damaged variants, physical exposures and semantic labels separately.
Interpretability requires semantic fidelity/calibration, actual rule derivations,
and an offline evidence correction followed by a new optimization and rollout,
as motivated by [Koh et al. (2020)](https://proceedings.mlr.press/v119/koh20a.html).
Include a concrete NSP failure and a better physically executed placement; distinguish
an accuracy failure from actual loss of the encounter.

## Historical grounding and artifacts

[JPL's DS1 navigation summary](https://descanso.jpl.nasa.gov/DPSummary/DS1_Navigation_Primary.pdf),
§§5.2.2–5.2.3, connects insufficient detector response and probable cosmic-ray false
pointing with lost Braille imagery, and documents later pointing offsets around
optical scratches. [Borrelly planning](https://www.jpl.nasa.gov/nmp/ds1/arch/mrlog70.html)
motivates finite reacquisition time; it described a risk, not a Borrelly failure.
[Rosetta's May 2016 event](https://blogs.esa.int/rosetta/2016/05/30/rosetta-safe-mode-5-km-from-comet/)
concerned star-tracker/attitude loss, an analogy explicitly excluded from this plant.
The numerical constants here are research assumptions, not reconstructed flight values.

Canonical diagnosis credits MARPLE, Fesq, Stephan & McNamee (1992). Recovery
comments retain Barltrop, Levison & Kan (2006) and Ferguson et al. (2018) for bounded
mission-style FP and verified resumption. Save source/asset hashes, versioned
caches, checkpoints, optimizer/executive traces, calibration, replay comparisons,
images, Markdown and standalone HTML in
`/mnt/data1/saas-workdir/reports/opnav-continuous-tracking`. Preserve previous reports.
Named shapes, PDS plates, PLY/OBJ assets and independent renderer validation remain
supported.
