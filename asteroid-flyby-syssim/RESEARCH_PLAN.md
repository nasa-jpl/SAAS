# Neuro-Symbolic Programming for Spacecraft Fault Protection

## Research and Paper Plan

Working research concept · Revised 17 September 2026

This study investigates whether learned diagnostic evidence, combined with explicit Scallop recovery rules, can improve spacecraft fault protection when physical models are incomplete, relevant internal states are difficult to observe, or image-based conditions are expensive to characterize analytically. Two example applications motivate the work: a transient thermal fault with persistent reaction-wheel consequences, and unreliable optical navigation during an asteroid encounter. The primary comparison changes the source of diagnostic evidence while retaining a common recovery program. Useful findings may concern recovery performance, modeling effort, sensitivity to model mismatch, or the engineering value of inspectable decisions; every research question need not favor NSP for the study to be compelling.

## Contents

1. [Central thesis](#1-central-thesis) — The engineering argument and intended audience.
2. [Research questions](#2-research-questions) — Questions and anticipated opportunities.
3. [Proposed architecture](#3-proposed-architecture) — Evidence, history, rules, and training.
4. [Literature review strategy](#4-literature-review-strategy) — Livingstone, MONSID, and related learning work.
5. [Limitations and proposed responses](#5-limitations-and-proposed-responses) — Explicit comparison with existing approaches.
6. [Example 1: cascading thermal and RWA faults](#6-example-1-cascading-thermal-and-rwa-faults) — Persistent consequences of a transient upstream fault.
7. [Example 2: asteroid optical navigation](#7-example-2-asteroid-optical-navigation) — Learning where diagnostic perception models are burdensome.
8. [Benchmark systems and ablations](#8-benchmark-systems-and-ablations) — Three systems sharing Scallop rules.
9. [Metrics](#9-metrics) — Recovery, detection, calibration, and engineering effort.
10. [Interpretability and conditional assurance](#10-interpretability-and-conditional-assurance) — Queryable recovery behavior and its scope.
11. [Likely critiques and planned responses](#11-likely-critiques-and-planned-responses) — Questions the experiments can resolve.
12. [Experimental progression](#12-experimental-progression) — A focused initial study and extensions.
13. [Proposed paper structure](#13-proposed-paper-structure) — Sections and supporting figures.
14. [Possible contributions](#14-possible-contributions) — Several routes to a useful result.
15. [Intended message to the FP community](#15-intended-message-to-the-fp-community) — Relevance to spacecraft engineering.
16. [References and implementation reading](#16-references-and-implementation-reading) — Linked bibliography with reading priorities.

## 1. Central thesis

Model-based diagnosis (MBD) derives diagnostic conclusions from explicit representations of system behavior. Livingstone/L2 and MONSID provide spacecraft-relevant examples, with different modeling commitments: L2 reasons over discrete component modes and their evolution, while MONSID uses nominal-behavior constraints without requiring explicit models of individual faults. Their capabilities establish a strong foundation for this study. [1–3]

The proposed research concerns the engineering work required to extend that foundation into difficult observation domains. De Kleer and Kurien identify observation noise, complex hybrid dynamics, degradation, and the effort of obtaining adequate diagnostic models as continuing challenges. [1, §9] Our working hypothesis is that learned relations can reduce the amount of detailed diagnostic modeling needed in selected spacecraft FP applications, while declarative rules retain explicit control over how evidence influences recovery.

The architecture places neural inference at interfaces where relationships are uncertain or burdensome to specify: the relationship between a wheel's operational history and its present degradation, or between an asteroid image and the reliability of its navigation measurement. Scallop composes this evidence with engineering knowledge, spacecraft state, and permissible recovery actions. Its support for differentiable reasoning also provides a route to training learned relations from downstream supervision. [7]

**The central proposition is that NSP can provide useful spacecraft FP capability with less dependence on detailed diagnostic models, while preserving an inspectable recovery program.** Reduced modeling effort is a proposition to investigate alongside performance, including the effort needed to obtain training data and maintain learned models.

The intended audience includes NASA and JPL fault-protection engineers considering where learning could fit within existing autonomy architectures. The study can support further investigation through a well-characterized advantage in either example, a useful hybrid integration, or comparable recovery with a simpler diagnostic representation. It does not depend on replacing MBD throughout the spacecraft.

## 2. Research questions

| Question | Investigation | Potentially useful finding |
|---|---|---|
| **RQ1: Model mismatch** | How do the three evidence configurations behave as physical parameters, latent dynamics, or observation models depart from their development assumptions? | Learned evidence improves recovery or detection at comparable false-positive rates over an identified range of mismatch. |
| **RQ2: Cascading faults and history** | Does a learned history representation help connect a cleared upstream thermal fault to persistent RWA impairment? | History improves recovery-relevant discrimination, especially when current measurements look similar across different causes. |
| **RQ3: Modeling effort** | What engineering work is required to represent thermal/lubrication effects or image-domain validity conditions? | Learning supplies useful diagnostic relations with fewer manually specified dependencies or less adaptation effort. |
| **RQ4: Supervision availability** | Can downstream supervision help train learned facts when intermediate labels are sparse? | Useful recovery behavior persists with reduced intermediate supervision; the benefit may depend on the predicate and scenario. |
| **RQ5: Recovery transparency** | What can engineers inspect or check about the common Scallop recovery policy? | Concrete explanations, conflict queries, or conditional action properties make the learned evidence usable within an explicit FP design. |

These questions guide a staged investigation. The RWA and imaging examples may support different conclusions, and RQ4 can follow the initial evidence-source comparison if that comparison already provides a coherent paper.

## 3. Proposed architecture

### 3.1 Evidence and recovery

All benchmark configurations use the following structure:

$$
\text{observations and command history}
\longrightarrow \text{diagnostic evidence}
\longrightarrow \text{shared Scallop rules}
\longrightarrow \text{recovery recommendation}.
$$

Diagnostic evidence can come from MBD, learned models, or both. Each configuration also receives the same directly available operational facts, such as spacecraft mode, actuator availability, command inhibits, observation age, and mission phase. “Learned facts only” refers to the diagnostic evidence source; it does not remove deterministic spacecraft context.

An evidence interface records the predicate, object, timestamp or interval, source, and uncertainty representation. Candidate predicates include:

```text
wheel_friction_abnormal(wheel, time)
persistent_wheel_impairment(wheel, time)
thermal_history_supports_degradation(wheel, time)
opnav_unreliable(image, time)
target_partially_visible(image, time)
backup_attitude_control_available(time)
reconfiguration_allowed(time)
```

These are proposed semantic interfaces, not a commitment to diagnosing every latent physical variable. If the available observations support only a recovery-relevant impairment class, the interface should express that class instead of an unjustifiably precise lubricant diagnosis.

### 3.2 Learned fault history

A sequence encoder summarizes past telemetry and commands:

$$
h_t=f_\theta(y_{t-H:t},u_{t-H:t},m_{t-H:t},\Delta t),
\qquad p_t=g_\theta(h_t,y_t).
$$

Here, $y$ denotes measurements, $u$ commands, $m$ missing-data indicators, and $H$ the history horizon. The embedding can represent exposure duration, delayed changes in friction, and recovery after a thermal event without requiring a separate hand-written transition for every trajectory. Whether it learns useful relationships is an experimental question.

Predicate heads translate the embedding into named evidence for Scallop. Interpretability applies to those outputs and the subsequent rules; individual embedding coordinates need not have engineering meanings. Partial labels or independently measurable auxiliary targets can anchor the heads where semantic interpretation matters.

### 3.3 Training through recovery

Scallop supports probabilistic and differentiable relational reasoning, with Python/PyTorch integration. [7,8] A proposed training objective is

$$
\mathcal L=\mathcal L_{\mathrm{recovery}}
+\lambda_{\mathrm{aux}}\mathcal L_{\mathrm{semantic}}.
$$

Recovery supervision can use acceptable-action labels or simulated costs for candidate actions. An initial implementation can supervise Scallop action scores with these targets; it need not differentiate through the spacecraft simulator. A simulator's terminal outcome does not by itself supply a gradient through a nondifferentiable physical rollout.

The rules encode permissible action relationships and remain common across the benchmark. A later within-configuration experiment can compare independently trained predicate heads with heads trained through Scallop, addressing RQ4 without introducing another architectural baseline.

## 4. Literature review strategy

### 4.1 MBD foundations and spacecraft heritage

Use de Kleer and Kurien to establish consistency-based reasoning, compositional models, and support for multiple faults. Their survey also motivates studying diagnostic-model construction and uncertainty. [1] Livingstone/L2 is particularly relevant because it already tracks system evolution; the paper should attribute any history-related improvement to the learned representation or modeling economy, rather than to an alleged absence of temporal MBD. The EO-1 lessons describe practical difficulties associated with discrete abstractions and continuous behavior. [2]

MONSID provides the nominal-model comparator. Its published description explicitly avoids requiring enumerated fault models, and its health assessment can be integrated with recovery software. [3] Include the accompanying assurance literature as a reference for correctness and completeness questions, rather than treating explicit assurance as an NSP invention. [4]

If the experiments use our own diagnostic implementation, describe it as an MBD comparator informed by these approaches. Results should be attributed to the implementation and model tested, not presented as measurements of Livingstone or MONSID unless those systems are actually used.

### 4.2 Existing combinations of models and learning

Pesola et al. combine model-generated residuals with data-driven analysis for spacecraft fault detection and evaluate the approach using injected faults in an attitude-control hardware-in-the-loop campaign. [5] This is directly relevant prior work. The proposed contribution extends the investigation toward recovery composition, latent fault history, and potentially outcome-supervised neural predicates.

Recent RWA work also combines physics-derived features with a learned classifier for friction anomalies. [6] Review this alongside the lubricant-estimation study in [10] when choosing learned features and physical-model assumptions. These papers help avoid framing model-plus-learning diagnosis itself as novel.

### 4.3 Scallop and optical navigation

The Scallop paper supplies the reasoning and learning foundation; its documentation supplies the implementation route. [7,8] Small-body navigation studies provide the application motivation and candidate observation pipelines. Villa et al. report a radial-distance estimation bias that they attribute as likely related to visual tracking under changing lighting and perspective. Morrell et al. report differing error and track-duration characteristics across feature-tracking methods. [11,12] Section 7 uses these findings to motivate a proposed FP experiment, rather than claiming that either paper already demonstrates NSP benefits.

## 5. Limitations and proposed responses

| Issue | Existing capability or limitation | Proposed NSP response and evidence to seek |
|---|---|---|
| Diagnostic-model construction | Adequate behavioral models require engineering effort; noise and complex dynamics complicate diagnosis. [1] | Learn selected relations and document what physical assumptions and manual adaptations they replace. |
| Continuous and latent behavior | L2's discrete abstraction creates an interface problem for continuous dynamics. Nominal quantitative models offer another approach but still need a useful representation of the relevant relationships. [2,3] | Combine physical evidence with a learned history embedding; compare against progressively enriched physical models. |
| Persistent consequences of a cleared fault | Temporal and multiple-fault reasoning are available in MBD. [1,2] The proposed challenge is representing a particular latent degradation mechanism under mismatch. | Test whether history helps distinguish lasting impairment from a harmless thermal transient or an unrelated wheel anomaly. |
| Sensitivity under mismatch | Detection performance depends on how residual uncertainty and decision thresholds are treated; diagnostic benchmarking distinguishes false positives, missed detections, and detection delay. [13] | Compare sensitivity and recovery across thresholds, including matched false-positive operating points. |
| High-dimensional observations | Published small-body tracking studies show performance variation with the observation conditions and tracking method. [11,12] | Learn image-conditioned reliability evidence and combine it with mission and estimator context. |
| Sparse intermediate labels | A proposed data regime provides more outcome information than labels for latent lubricant state or image failure mechanism. | Explore training through recovery rules, using semantic supervision where available. |
| Inspectability of learned FP | MONSID assurance is established related work. [4] A learned evidence source introduces an additional uncertainty boundary. | Preserve explicit rules and inspectable derivations; characterize semantic evidence separately from policy properties. |

## 6. Example 1: cascading thermal and RWA faults

### 6.1 Motivation and physical grounding

The primary reaction-wheel assembly (RWA) example is a **transient upstream thermal fault with persistent latent damage that reduces wheel capability at higher operating speeds**.

Rosetta's wheel-maintenance report describes relationships among lubrication, thermal gradients, friction, and bearing behavior, including the use of indirect friction and vibration evidence during maintenance. It also reports that a changed heater-switching pattern could not be identified conclusively as cause or effect. [9] Separately, Alidadi and Rahimi treat lubricant temperature as an unmeasured state estimated from wheel speed and motor current before estimating lubricant degradation. [10]

[Fischer et al. (2019)](https://doi.org/10.3390/lubricants7020019) relate lubricant starvation to rolling frequency and inadequate replenishment in grease-lubricated contacts. This motivates a speed-dependent expression of damage: surviving lubricant supply can support low-speed motion but become inadequate during a higher-speed task. These studies motivate latent-state inference and careful causal interpretation; the proposed cascade is an engineered surrogate, not a calibrated bearing model or a reconstruction of a proven Rosetta thermal-control failure.

### 6.2 Proposed fault sequence

Inject a temporary thermal-control anomaly that produces an unfavorable temperature or thermal-gradient history at the wheel. In the truth model, the event changes an effective lubricant or bearing-health state. The upstream fault then clears and measured housing temperature returns toward normal. Damage persists, but low-speed exercise can remain mechanically consistent until a higher-speed task exposes increased drag:

$$
\begin{aligned}
&\text{transient thermal-control fault}\\
&\quad\rightarrow \text{abnormal thermal exposure}\\
&\quad\rightarrow \text{latent lubricant/bearing-state change}\\
&\quad\rightarrow \text{increased friction in a higher-speed operating regime}\\
&\quad\rightarrow \text{reduced attitude-control performance}.
\end{aligned}
$$

A minimal simulation can couple wheel dynamics to a slow health state:

$$
J\dot\omega=k_t i-\tau_f(\omega,T_b,\ell)-\tau_{\mathrm{load}},
\qquad
\dot\ell=-g(T_b,\nabla T,\omega,\ell).
$$

Here, $\ell$ is an effective lubricant/health variable and $T_b$ a bearing temperature. The degradation law and exposure range are experimental modeling choices to be selected using [9,10] and sensitivity analysis. They should not imply that ordinary heating necessarily damages a wheel: the Rosetta report also describes beneficial thermal interventions. [9]

Flight-like inputs comprise wheel speed, motor current, commands, available temperatures, spacecraft attitude error, and their histories. The algorithm does not receive simulator truth for lubricant condition. Internal lubricant state is the motivating hidden variable; readily measured housing temperature need not uniquely determine it.

### 6.3 Why the history changes FP decisions

The example FP question is: **After the thermal indication clears, can this wheel safely perform the upcoming higher-speed task, or should control transfer to the backup?**

A current-state diagnosis may correctly find the wheel consistent during low-speed exercise without establishing its capability in the upcoming operating regime. Historical thermal evidence may predict a loss of that capability even after housing temperature recovers. Scallop combines this evidence with backup availability and reconfiguration permission to recommend keeping the primary or transferring before the task begins.

This creates an operational test of the history representation: does it help avoid demanding more capability than a damaged wheel retains, while preserving wheels that recovered from a harmless transient? Attribution to the original thermal event is useful when it affects that decision or the engineering explanation. Exact lubricant chemistry need not be inferred when several mechanisms share the same response.

### 6.4 MBD, mismatch, and detection tradeoffs

Provide the MBD arm with a credible nominal wheel/thermal model and access to the same historical observations. The initial implementation uses measured housing temperature as an approximation for bearing-fluid temperature: exhaustively modeling the hidden temperature and degradation mechanism is the engineering difficulty this study explores. An enriched **A+** model with a thermal observer or degradation state is a possible later extension, documented in the diagnostic code but neither implemented nor evaluated initially. The lubricant estimator in [10] motivates that extension and establishes that hidden-state estimation remains a legitimate physical-model approach.

The nominal diagnostic model omits the relationship between thermal history, latent damage and speed-dependent friction. This allows the experiment to test prediction of future capability beyond current mechanical consistency. Vary uncertainty in thermal coupling, sensor lag, friction coefficients, degradation response, starvation onset and initial health. Separate parameter error from omission of a relationship. Also test learned models on held-out mechanisms or parameter ranges so that the experiment exposes learning's own mismatch sensitivity.

De Kleer and Kurien's discussion of noise and diagnostic-model adequacy motivates this experiment. [1, §9] Our operational interpretation is that widening an MBD residual tolerance to accommodate mismatch can hide smaller fault signatures, whereas tightening it can flag nominal variation. This is a threshold-based inference to test, rather than a claim that the survey proves a universal ranking of methods. Use the false-positive, missed-detection, and delay distinctions in [13] to report the tradeoff for all three configurations.

### 6.5 Initial scenario set

Use a compact set of contrasting trajectories:

- A thermal transient that leaves latent damage, with increased drag emerging during the higher-speed task.
- A comparable thermal transient followed by full recovery.
- Wheel impairment without an upstream thermal fault.
- Nominal changes in load, wheel speed, and thermal environment.

Extensions can introduce friction-driven self-heating, an unrelated earlier thermal event, or missing historical samples. These distinguish predictive history from a shortcut that labels every thermal event as future degradation. The initial implementation uses one fixed GRU; comparisons with current telemetry, engineered summaries, or other architectures are deferred. It can establish feasibility of learned evidence, but cannot establish a history-architecture advantage.

### 6.6 Initial implementation and feasibility experiment

The runnable study lives in `asteroid_flyby_syssim/study/rwa`; its coupled physical node and fault profiles live in `nodes/rwa` and `faults`. It uses one rotational axis, a 5 kg m² body, and two wheels with 0.003 kg m² rotor inertia and 0.12 Nm motor limits. Integration runs at 0.1 s, telemetry at 1 Hz. Exercise lasts 0–80 s, followed by a quiet interval to 120 s and a higher-demand task through 180 s. The reference follows $A[1-\cos(2\pi t/20)]$, with phase restarted at the task boundary and amplitude coefficients of 0.08 rad during exercise and 0.18 rad during the task. These correspond to approximate peak wheel speeds of 42 and 94 rad/s, below the 120 rad/s limit. One decision at 120 s selects keeping the primary or transferring to the healthy backup with a 0.5 s motor-drive interruption. Both candidate trajectories share parameters, initial state and sensor-noise realizations, and are identical through the decision.

The accelerated thermal surrogate has an 8 s housing cooling time, a 12 s bearing lag and persistent damage $d$. Its thermal equations are $\dot T_h=(20-T_h)/8+q/8$, $\dot T_b=(T_h-T_b)/12$ and $\dot d=0.02\max(T_b-45,0)(1-d)$. Speed-dependent drag is defined by

$$
z=\max\left(\frac{|\omega|-\omega_s}{8},0\right),\qquad
a(\omega)=\frac{z^2}{1+z^2},\qquad
b=10^{-5}\exp[-0.02(T_b-20)]\bigl(1+300d\,a(\omega)\bigr).
$$

Rotor friction is $b\omega$ using speed relative to the body in rad/s. The starvation threshold $\omega_s$ varies over 50–60 rad/s, placing exercise below the activation range and the task above it. The law depends on physical speed and damage, not the decision clock. A 40 W pulse over 20–60 s creates damage; a 20–28 s pulse recovers; a separate local fault adds 0.002 Nms drag from 35 s. These are illustrative, accelerated experimental constants, not lifetime predictions. The ideal fast controller uses physical angle/rate; fault protection receives noisy speed, current, housing temperature, attitude, reference and command telemetry. Motor self-heating and sensor faults are deferred.

Arm A uses canonical syssim constraint suspension on measured one-second rotor-momentum and housing-cooling balances. The first unavailable interval is unresolved. Three consecutive informative intervals confirm wheel impairment; quiet intervals retain suspicion, and fresh consistent excitation plus qualified cooling can release it. B adds learned operational risk to A; C explicitly marks model evidence unavailable. All arms use the same recovery rules. MBD confirmation requests transfer; learned risk can also request transfer, without multiplying correlated model and neural confidence scores.

The fixed learner is a one-layer 16-unit GRU with final-state and temporal-max pooling. It learns primary-continuation failure risk through C's Scallop policy, using action-outcome supervision and a minimum-change recovery objective. B and C reuse the same checkpoint. Train/validation/test sets contain 256/128/128 independent balanced episodes; two separate 64-episode stress sets change bearing lag to 18–24 s or split the heat pulse. Three initialization seeds use the same episode splits. Training-only normalization and residual envelopes, validation-selected checkpoints and decision thresholds, and untouched test outcomes separate fitting from evaluation. Confirm the frozen checkpoints and thresholds on a further 256 episodes from an independent seed without refitting. There is no enriched MBD or architecture comparison in this run.

The physical gate requires the representative action contrasts and at least one successful candidate action for every generated episode; failures stop training and are reported, never silently excluded. Report success, unsafe keep, unnecessary transfer, physical margins, historical confirmation times, decision latency, risk calibration, threshold curves, episode-level uncertainty and paired cost differences. Always-keep and always-transfer policies bound the recovery comparison. Target a smoke run under one minute and the initial study under ten minutes. If the basic MBD already solves these cases, report the lack of incremental learned benefit and use that result to guide the next experiment.

### 6.7 Finite-trace temporal reasoning and task labels

Use a small explicit subset of finite-trace LTL, with closed endpoints and a declared sampling clock, rather than a general formula parser. In the online 1 Hz prefix, a previously observed hot housing followed by ten consecutive fresh samples below 25 C establishes `hot_then_cooled`; this fact alone never establishes impairment. Missing samples break qualification runs. Mechanical confirmation and requalification are temporal rules over informative observations. The transfer rule additionally requires an available backup and permission to reconfigure.

Offline candidate success is $G(\text{hard limits})\land F_{[0,10]}G_{[t,\,end]}(\lvert e_\theta\rvert\le1^\circ)$ on the complete 120–180 s trajectory at integration cadence. Thus there must be a time within the first ten seconds after the decision from which tracking stays within one degree through the horizon. Hard limits require tracking error at most ten degrees and wheel speeds at most 120 rad/s throughout. An empty, missing or truncated horizon cannot certify success. These labels use evaluation truth; online inference receives no future samples or latent bearing state.

Scallop evaluates temporal facts with Boolean/unit provenance. Its differentiable recovery context attaches each exclusive learned hypothesis once to a deterministic action route, preventing repeated temporal witnesses from inflating evidence. Training differentiates through this recovery composition, not through the simulator or an LTL robustness objective. Recommendation weights are policy support, while learned-risk calibration is checked against actual primary-continuation failure. Finite-trace semantics follow De Giacomo and Vardi, *Linear Temporal Logic and Linear Dynamic Logic on Finite Traces*, IJCAI 2013 ([paper](https://www.cs.rice.edu/~vardi/papers/ijcai13.pdf)).

## 7. Example 2: asteroid optical navigation

### 7.1 Remaining capability under incomplete models

A spacecraft needs repeated optical bearings during an asteroid encounter. Local
detector degradation can leave useful imaging capability, but its consequences
depend on target appearance, footprint and the remaining acquisition window.
The study tests whether learned functional evidence, composed through recovery
rules, reduces the training or annotation data needed for effective reconfiguration.
It does not assume that a damaged component must be avoided completely.

[Pill and de Kleer (DX 2024)](https://doi.org/10.4230/OASIcs.DX.2024.6), §§3.1,
3.4, 3.5, 3.12–3.14 motivate functional loss, graded degradation, approximate
diagnostic models and scarce fault data. Temporal planning is shared with MBD;
the contested capability is its image-to-navigation-quality model.

Keep two syssim-injected detector faults: excess dark-current generation and
reduced incident-photon response. Patches vary continuously in severity and
extent and may cross several cells of a common 6×6 detector grid. Dark calibration
can identify sufficiently strong dark-current damage. Without a fresh flat field
or known scene, normal dark response does not establish normal photosensitivity.
The mechanisms are simplified surrogates grounded in [Becker et al.'s JPL tests](https://nepp.nasa.gov/files/16411/08_164_3_JPL_Becker.pdf)
and [Rao, Wang & Theuwissen (2007)](https://www.harvestimaging.com/pubdocs/115_2007_sep_ESSDERC_gamma_degradation.pdf).

### 7.2 Closed-loop plant and a continuous decision

Prescribe a straight-line encounter with actual mesh scale and timing derived
from distance/speed. Reuse Mitsuba optics, detector noise and classical OpNav.
A four-state bearing/rate filter feeds the next finite-rate camera-pointing update,
so biased optical measurements can displace the subsequent target footprint.
Every method receives the same three science images, five shutter-closed calibration
frames, attitude estimate and independent onboard prior.

Choose one continuous `(u,v)` detector position, then acquire eight images. Do
not replan placement during the episode. Common blob association and dark-based
hot-pixel masking precede filter acceptance. Two missed acquisitions enter a
bounded five-position search; two confirming detections restore tracking. Search
exhaustion or missing either of the final two genuine observations loses the
imaging encounter. Ordinary attitude control remains operational.

[JPL's DS1 navigation summary](https://descanso.jpl.nasa.gov/DPSummary/DS1_Navigation_Primary.pdf)
connects weak camera response and false tracking with missed Braille imagery, and
documents later off-center target placement around optical scratches.
[Borrelly planning](https://www.jpl.nasa.gov/nmp/ds1/arch/mrlog70.html) motivates a
limited reacquisition window. These ground the mechanisms, not the chosen constants.

### 7.3 Shared numerical optimization and functional evidence

Minimize time-integrated squared bearing error at matched encounter reliability,
with small recovery-motion and unavailable-time penalties. Retention is a separate
metric: both final-quarter observations must be accepted and associated with the
true asteroid. A policy can retain lock while failing the 1 mrad accuracy scale.

All policies use the same 64 Sobol candidates plus current/center, four round-robin
compass refinements, deterministic ties, duplicate cache and 256-query budget.
Refinement begins at width/8 and stops below 0.25 pixel. Enforce predicted footprint
containment and the common loss-risk limit before minimizing continuous cost.
If no point meets the risk limit, choose the least-risk feasible point; if none
fits, invoke common bounded search. Inference never renders future images.

Canonical syssim constraint suspension checks regional dark response, independent
bearing agreement and pointing consistency. A stronger classical control adds
measured-image registration. Its approximate uniform-footprint quality model
competes with a small CNN predicting continuous signed bias, covariance and dropout.
The CNN receives measured images/crops, detector coordinates, calibration, prior
context and the same MBD features. Unobserved detector coverage stays explicit.
True masks, healthy partners, body identity and future outcomes remain offline.

The shared predictor propagates systematic bias and covariance through 256
prefix-conditional acquisition histories. Scallop composes tracking, reacquisition,
critical-window observation count and completion. Full-history evidence appears
once in weighted aggregation; actual rule witnesses and procedural parity are
checked. This is bounded finite-trace reasoning, not general LTL synthesis.

### 7.4 Matched comparisons and scientific gates

Compare retain, blind continuous optimization, MBD, registered MBD, and MBD-else-blind
using the same controller, search and action domain. The offline informed-field
probe receives true response and healthy photometry to test predictor adequacy;
the best-tested physical reference uses rendered outcomes. Neither is an inference
method. Bounded recovery and verified resumption retain the
[JPL fault-protection grounding](https://ntrs.nasa.gov/citations/20100021298).

Use 16 development groups before freezing a separate 128-group Ceres/Vesta pilot.
Require best-tested retention ≥95%, a conventional control with loss ≤5%, informed
loss ≤5% and at most two points above the strongest qualifying control, informed
error at least 20% lower than that control, and predictor-selected error within
10% of the best-tested reference with at most two points greater loss. Failed
gates stop training and remain the scientific result.

After passed gates, compare direct continuous value learning, supervised quality
predicates composed through Scallop, and NSP-trained predicates. Match the encoder,
observations, outcome labels and budgeted semantic labels; only NSP adds recovery
regret through the differentiable rule aggregation. Sweep 32–512 independent
groups, separately vary 0–512 annotations, and use three seeds. Validation chooses
checkpoints and risk operating points under the same realized-loss target.

Separate ordinary Ceres generalization, held combinations of familiar factors,
and Eros appearance transfer. Keep healthy/damaged partners and all counterfactuals
grouped. Measure accuracy versus episode/annotation budget at matched reliability,
with group-bootstrap intervals and seed spread. The intended finding is reaching
a fixed accuracy/reliability target with fewer examples, not presumed NSP superiority.

Require calibrated semantic evidence, actual rule derivations and interventions
following [Koh et al.](https://proceedings.mlr.press/v119/koh20a.html). Demonstrate
a concrete NSP failure and a better rendered alternative, distinguishing bearing
error from loss of the encounter. Preserve code-level historical provenance,
images, source/asset hashes, traces, Markdown and standalone HTML in saas-workdir.
The detailed numerical protocol is in
[study/opnav/STUDY_PLAN.md](asteroid_flyby_syssim/study/opnav/STUDY_PLAN.md).

## 8. Benchmark systems and ablations

### 8.1 Three primary systems

| System | Diagnostic evidence supplied to the same Scallop rules | Main comparison |
|---|---|---|
| **A. MBD → Scallop rules** | Facts from a physical/behavioral diagnostic model. | Establish what explicit diagnostic modeling provides. |
| **B. MBD + learned facts → Scallop rules** | MBD evidence augmented by learned history or image predicates. | Measure the incremental value of learning and an integration path for existing MBD. |
| **C. Learned facts → Scallop rules** | Diagnostic predicates inferred from observations and history. | Explore how much explicit diagnostic modeling can be replaced while retaining recovery structure. |

All three use the same operational facts, action definitions, recovery constraints, and rule version. Rules can accommodate unavailable evidence explicitly so that an absent learned predicate does not silently disable a legitimate MBD recovery route. Freeze those shared semantics before the main evaluation.

The hybrid arm needs an explicit evidence-combination policy. MBD residuals and learned facts derived from the same telemetry are correlated; combining their scores as independent probabilities could inflate confidence. Preserve source information and use a documented fusion treatment consistent with the selected Scallop provenance semantics. [7,8]

This design isolates evidence-source effects **within a shared Scallop architecture**. It supports conclusions about adding or replacing diagnostic evidence. Because every arm uses Scallop, it does not independently measure Scallop's benefit over another reasoning engine or over a purely neural recovery policy. Interpretability and rule-checking results provide a separate architectural contribution.

### 8.2 Focused ablations

Start with model mismatch and history, selecting additional sweeps as the findings warrant:

| Ablation | Comparison within the three-system design | Question addressed |
|---|---|---|
| Model mismatch | Vary parameters or omitted dependencies; include an enriched MBD model. | Where do learned facts help, and where do models remain sufficient? |
| History representation | Current observations, simple history summaries, and learned history embeddings within B/C. | Does the embedding supply useful information beyond an easily engineered summary? |
| Intermediate supervision | For example, 100%, 50%, 10%, and 0% availability for selected predicate labels. | Which semantic or recovery outputs can be learned with sparse intermediate labels? |
| Training through Scallop | Independently trained heads versus task-supervised heads through the same rules, within B/C. | Does differentiable composition add value in this data regime? |

These ablations are follow-on studies for the initial RWA implementation: A+ and history/GRU architecture comparisons are explicitly deferred along with supervision and training-route ablations. The first RWA run varies physical mismatch and evaluates A/B/C with one fixed learner. Zero labels for a selected latent predicate does not necessarily mean zero auxiliary supervision for every other output. State exactly which labels are removed.

## 9. Metrics

### 9.1 Primary FP outcomes

Prioritize successful mitigation/recovery, unsafe or unnecessary action rates, and detection/recovery delay. Relate those outcomes to the scenario: pointing-error accumulation and retained control authority for RWA, or navigation error and target retention for OpNav. Report diagnostic/root-event accuracy when reliable truth exists and when the distinction affects recovery.

Sensitivity should be assessed alongside false positives, using threshold curves and selected operating points with comparable false-positive rates. Record false recovery actions separately from false diagnostic alerts. Define whether rates are per episode or per observation, because repeated samples within one incident should not be mistaken for independent events. Diagnostic evaluation literature provides the basis for separating detection, isolation, and timing measures. [13]

Use held-out episodes and repeated runs to characterize variability. A small set of well-explained comparisons is an appropriate starting point; every metric need not become a separate experiment.

### 9.2 What calibration means

**Probabilistic calibration asks whether the learned predicates' stated probabilities agree with how often their intended events actually occur.** For example, among cases assigned roughly 0.8 probability of `opnav_unreliable`, roughly 80% should meet the specified unreliability definition. This is the probability-versus-observed-frequency interpretation used in calibration work. [14]

Assess calibration using held-out semantic labels or evaluation-only simulator truth, with reliability plots and a probabilistic score such as Brier score or log loss. Calibration is evaluated over groups of cases; it does not reveal an exact individual-case probability. Nor does it establish that an unconstrained latent predicate acquired its intended meaning. If lubricant-state truth is unavailable, report that semantic calibration cannot be directly measured for that predicate and evaluate observable outcomes instead.

Scallop output scores also depend on evidence dependencies and provenance semantics. Do not label every derived score a calibrated probability without specifying its interpretation and checking it.

### 9.3 Engineering effort and model dependence

Maintain a lightweight development record: equations and dependencies introduced, parameters requiring identification, manual model revisions, data and label preparation, and hands-on adaptation effort for new conditions. Use it to support a bounded claim about what was easier in these examples. A controlled organizational productivity study is not an initial requirement.

Useful reporting includes comparable recovery with a simpler diagnostic model, the gain from enriching that model, and the remaining effort required by the learned alternative. This makes the modeling-burden argument assessable without demanding a universal cost ranking.

## 10. Interpretability and conditional assurance

The common recovery program provides an explicit mapping from diagnostic evidence and spacecraft context to candidate actions. Proposed engineering queries include:

- Can `accept_opnav(image, time)` and `reject_opnav(image, time)` both be selected for the same update?
- Can a wheel reconfiguration be issued while the corresponding inhibit is active?
- Which earlier observations and rules supported the conclusion that wheel impairment persisted after thermal recovery?
- What fallback is selected when evidence is uncertain or stale?

For probabilistic reasoning, distinguish simultaneous support for alternative hypotheses from simultaneous issuance of conflicting commands. Define the action-selection and arbitration layer, then check that layer together with the rules. Scallop's provenance framework informs how derivations can be tracked, but a useful engineering explanation interface is part of the proposed implementation. [7,8]

For a finite symbolic abstraction, the study can enumerate selected states and test action constraints. For example, a property may state that an inhibited reconfiguration is never issued over the checked state set. Such a result is conditional on the abstraction, input assumptions, and command-selection semantics. It does not establish that a neural observation is correct or that every permitted action is physically safe in an unmodeled state.

This approach builds on the broader MBD assurance agenda. [4] Its contribution is to identify an inspectable recovery boundary around learned evidence. A focused set of queries and conditional checks is sufficient for an initial demonstration; a comprehensive flight-assurance case is a subsequent activity.

## 11. Likely critiques and planned responses

| Question or critique | Planned response |
|---|---|
| Temporal MBD can already represent a cascade. | Acknowledge that capability. [1,2] Compare the representation effort and mismatch behavior for the chosen latent mechanism, including an enriched MBD model. |
| Lubricant state can be estimated with a physical model. | Use the estimator in [10] as relevant prior work. Study the value of learned history when its parameters or dynamics are uncertain, rather than relying on an impossibility claim. |
| The thermal history is correlated with degradation but may not establish its cause. | Include recovered thermal transients, unrelated thermal events, and friction-induced heating. Evaluate causal attribution separately from recovery-relevant prediction. |
| The baseline's tolerances were chosen to make it fail. | Tune on development data, report the threshold tradeoff, and compare matched false-positive operating points. Apply equivalent selection discipline to learned thresholds. |
| A detailed illumination model could solve the imaging problem. | Treat the effort to build and adapt that model as part of the comparison. Include the corresponding training-data and rendering effort for learning. |
| Hybrid spacecraft diagnosis already exists. | Discuss Pesola et al. directly. [5] Position the work around declarative recovery, learned histories, and optional task-level training rather than hybrid detection alone. |
| All systems use Scallop, so what does the ablation establish? | It establishes the value of the evidence sources under a common recovery policy. Claims about differentiability can use the within-system training ablation; engine-to-engine superiority is outside this design. |
| Weak supervision may produce predicates with arbitrary meanings. | Anchor interpretable heads with available auxiliary labels, define operational events precisely, and avoid assigning physical meaning to embedding coordinates. |
| Simulation gives the learner privileged truth. | Separate truth used for evaluation, labels deliberately exposed for training, and flight-like inputs used for inference. Split by episode, mechanism, and object where appropriate. |
| A learned model also fails under distribution shift. | Include held-out dynamics and appearances, characterize confidence/fallback behavior, and report the regime in which performance changes. |
| Better root-cause accuracy may not improve protection. | Prioritize recovery outcomes. Treat finer attribution as an additional benefit only where it changes action selection or engineering understanding. |
| The learned-only configuration loses to the hybrid. | That can support the hybrid as a practical architecture. The research does not require removing useful physical models. |
| Several research questions show little improvement. | Scope conclusions to the demonstrated contribution. Modeling economy, a useful recovery-history example, or improved hybrid behavior can each justify further study. |

## 13. Proposed paper structure

| Section | Main content | Candidate figure or table |
|---|---|---|
| Introduction | Diagnostic-model effort, latent observations, and the proposed FP architecture. | Hero diagram showing common Scallop recovery and the two example applications. |
| Background and related work | MBD foundations, Livingstone/L2, MONSID, hybrid diagnosis, Scallop. | Compact limitations/opportunities table with citations. |
| Architecture | Evidence interface, learned history/image relations, recovery rules, optional training path. | Three evidence configurations feeding identical rules. |
| Experimental design | Common information, truth separation, mismatch, and outcome definitions. | Three-system table and scenario coverage. |
| RWA example | Thermal cascade, persistent hidden state, history, and recovery. | Timeline of upstream fault, temperature recovery, friction, and action selection. |
| OpNav example | Image reliability and diagnostic-model burden. | Example images with measurement errors, learned facts, and recovery decisions. |
| Results and engineering analysis | Selected performance curves, effort record, and policy queries. | Recovery versus mismatch; sensitivity versus false positives; one traced decision. |
| Discussion and conclusion | Supported regimes, remaining questions, and integration opportunities. | Evidence-based contribution summary. |

The paper can foreground the example with the clearest result and use the other as a complementary demonstration. A supervision-ablation figure belongs in the main paper if that result develops into a substantive contribution.

## 14. Possible contributions

1. **A concrete spacecraft FP architecture with learned evidence and declarative recovery.** The artifact includes a fact interface, shared rules, and worked application examples that engineers can inspect and adapt.

2. **A controlled comparison of diagnostic evidence sources.** The three-arm design identifies where learned facts augment physical diagnosis or reduce dependence on explicit diagnostic models.

3. **A cascading-fault example involving an unobserved persistent state.** The RWA study examines whether learned history supports useful action selection after an upstream symptom has cleared.

4. **Evidence about diagnostic-modeling effort in perception and latent dynamics.** Comparable outcomes with less manual diagnostic representation would support the proposed engineering argument, alongside any performance improvements.

5. **A focused demonstration of inspectable recovery or task-level learning.** Rule queries and conditional checks can stand as one contribution; evidence for training through Scallop can be added if the supervision study supports it.

These are possible contributions rather than cumulative acceptance criteria. The final paper should select the claims supported by the experiments and explain their practical scope.

## 15. Intended message to the FP community

The proposed architecture offers a way to introduce learned information where diagnostic modeling is costly while retaining an explicit recovery design. For the thermal cascade, that information concerns a latent consequence recorded indirectly in operational history. For asteroid navigation, it concerns the reliability of a measurement extracted from an uncertain visual scene.

The hybrid configuration is particularly relevant to engineering adoption because it can preserve existing diagnostic evidence and add learned relations incrementally. Flight relevance comes from the use of available observations, command history, operational inhibits, redundancy, and mission-level recovery outcomes. The research will identify where that composition is useful and what evidence remains uncertain, providing a concrete basis for further NASA/JPL investigation.

## 16. References and implementation reading

Numbered citations above identify supporting literature; proposed experiments and expected advantages are research design choices. The annotations below identify why each source is useful. Scallop documentation is a living resource; record the implementation version used in the experiments.

### MBD foundations, spacecraft practice, and assurance

**[1]** de Kleer, J., and Kurien, J. (2003). *Fundamentals of Model-Based Diagnosis*. IFAC Proceedings Volumes. [Author-hosted paper](https://www.dekleer.org/Publications/mbd-figure.pdf).

Review priority: high. Establishes MBD terminology and capabilities. Section 9 is useful for the noise, hybrid dynamics, degradation, and model-construction argument. The sensitivity/false-positive sweep in this plan is our experimental interpretation of those concerns.

**NOTE** There is also a good survey paper by de Kleer to help with motivation. 
Pill, I., and de Kleer, J. (2024). [Challenges for Model-Based Diagnosis](https://doi.org/10.4230/OASIcs.DX.2024.6). DX 2024. Research challenges in classical MBD

**[2]** Hayden, S. C., Sweet, A. J., and Shulman, S. (2005). *Lessons Learned in the Livingstone 2 on Earth Observing One Flight Experiment*. AIAA 2005-7000. [NASA record](https://ntrs.nasa.gov/citations/20060006365) · [Paper](https://ntrs.nasa.gov/api/citations/20060006365/downloads/20060006365.pdf?attachment=true).

Review priority: high. Use for spacecraft heritage, temporal capability, and the practical limits of discrete modeling. It prevents an overly narrow presentation of Livingstone as static component classification.

**[3]** Kolcio, K., and Fesq, L. (2016). *Model-based off-nominal state isolation and detection system for autonomous fault management*. IEEE Aerospace Conference. [DOI: 10.1109/AERO.2016.7500793](https://doi.org/10.1109/AERO.2016.7500793) · [MONSID technical resources](https://www.monsid.com/resources/) · [Official architecture overview](https://www.monsid.com/).

Review priority: high. Primary MONSID background. Distinguish nominal-model diagnosis from explicit fault-model enumeration, and health assessment from the executive that consumes it.

**[4]** Nikora, A., Srivastava, P., Fesq, L., Chung, S., Kolcio, K., and Prather, M. (2019). *Assuring Correctness, Completeness, and Performance for Model-Based Fault Diagnosis Systems*. IEEE Aerospace Conference. [DOI: 10.1109/AERO.2019.8741790](https://doi.org/10.1109/AERO.2019.8741790) · [NASA record](https://ntrs.nasa.gov/citations/20210009172).

Review priority: high for the assurance discussion. Provides the established MBD assurance context for selecting the narrower policy properties examined here.

**[5]** Pesola, E., Kolcio, K., Prather, M., and Ildefonso, A. (2023). *A Hybrid Model-Based and Data-Driven Framework for Automated Spacecraft Fault Detection*. Annual Conference of the PHM Society, 15(1). [Paper and PDF](https://papers.phmsociety.org/index.php/phmconf/article/view/3461) · [DOI: 10.36001/phmconf.2023.v15i1.3461](https://doi.org/10.36001/phmconf.2023.v15i1.3461).

Review and implementation priority: high. Closely related spacecraft work on learned residual analysis; use it to position the added recovery and history contributions and inform the hybrid evidence interface.

### RWA learning, physical mechanisms, and latent-state estimation

**[6]** Penacho Riveiros, A., Bastianello, N., Johansson, K. H., and Barreau, M. (2025; revised 2026). *Physics-Informed Detection of Friction Anomalies in Satellite Reaction Wheels*. arXiv:2509.04060, version 3. [Preprint](https://arxiv.org/abs/2509.04060v3).

Implementation priority: useful adjacent work. Combines physics-based feature extraction and a learned classifier. Consult for friction representations and simulation-based evaluation; it is not evidence for the proposed Scallop recovery architecture.

### Neuro-symbolic reasoning and implementation

**[7]** Li, Z., Huang, J., and Naik, M. (2023). *Scallop: A Language for Neurosymbolic Programming*. Proceedings of the ACM on Programming Languages, 7(PLDI). [DOI: 10.1145/3591280](https://doi.org/10.1145/3591280) · [Author preprint](https://arxiv.org/abs/2304.04812).

Review and implementation priority: high. Read for relational reasoning, provenance, and differentiable learning. The spacecraft recovery and data-efficiency claims remain questions for this study.

**[8]** Scallop project. *The Scallop Book* and official source repository. [Documentation](https://www.scallop-lang.org/doc/introduction.html) · [Repository](https://github.com/scallop-lang/scallop).

Implementation priority: high. Start with relation definitions, probabilistic provenance, Python integration, and differentiable input/output mappings. Choose and document the score semantics before combining diagnostic evidence.

### Physical grounding for the thermal cascade

**[9]** McMahon, P., Seiler, R., Accomazzo, A., Lodiot, S., Van Put, P., and Porta, R. (2017). *Inorbit Maintenance of the Rosetta Reaction Wheels (RWAs)*. European Space Mechanisms and Tribology Symposium. [Conference paper](https://esmats.eu/esmatspapers/pastpapers/pdfs/2017/mcmahon.pdf).

Review and scenario-design priority: high. Read Sections 2–3 for lubricant transport, maintenance evidence, and friction/thermal interactions. The report does not establish the exact upstream thermal-fault cascade proposed here.

**[10]** Alidadi, M., and Rahimi, A. (2023). *Fault Diagnosis of Lubrication Decay in Reaction Wheels Using Temperature Estimation and Forecasting via Enhanced Adaptive Particle Filter*. Sensors, 23(3), 1474. [DOI: 10.3390/s23031474](https://doi.org/10.3390/s23031474) · [Open-access paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC9919697/).

Implementation priority: high. Supplies a concrete physical approach to estimating hidden lubricant temperature and degradation. Use it to choose observable channels and to develop a credible enriched model comparator.

### Small-body navigation and observation quality

**[11]** Villa, J., et al. (2020). *Optical Navigation for Autonomous Approach of Small Unknown Bodies*. JPL preprint; NASA NTRS document 20220000864. [NASA record and abstract](https://ntrs.nasa.gov/citations/20220000864).

Review priority: high. Supports the specific bias/lighting/perspective motivation. Preserve the authors' qualification that visual-tracking limitations are a likely explanation of the reported bias.

**[12]** Morrell, B., et al. (2020). *Automatic Feature Tracking on Small Bodies for Autonomous Approach*. [NASA record and abstract](https://ntrs.nasa.gov/citations/20220000821).

Implementation priority: high for the observation pipeline. Provides the cited comparison of feature-tracking error and track duration; use it to select meaningful downstream reliability targets.

### Evaluation and calibration

**[13]** Feldman, A., et al. (2010). *Empirical Evaluation of Diagnostic Algorithm Performance Using a Generic Framework*. International Journal of Prognostics and Health Management, article 002. [Author-hosted paper](https://www.dekleer.org/Publications/ijPHM_10_002.pdf).

Evaluation priority: high. Provides common-condition diagnostic benchmarking and distinct detection/isolation metrics. Adapt its principles to cascading trajectories and recovery episodes rather than copying its original fault assumptions.

**[14]** Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. Proceedings of ICML, PMLR 70, 1321–1330. [Paper and bibliographic record](https://proceedings.mlr.press/v70/guo17a.html).

Evaluation priority: useful once probabilistic heads exist. Use for confidence interpretation, reliability diagrams, and calibration methods; separately define and evaluate the intended meaning of each predicate.
