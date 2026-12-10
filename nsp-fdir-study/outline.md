# NSP for FDIR: initial study outline

## 1. Research question

Can learned diagnosis trained through declarative recovery rules distinguish localized load faults from cascading supply faults, preserve service, and avoid unnecessary component replacements better than fixed-constraint diagnosis?

### Symbols used in the equations

| Symbol | Meaning and units |
|---|---|
| $s$, $l$ | Supply and load indices, each 0 or 1. |
| $t$, $\Delta t$ | Time (s) and integration step, $\Delta t=0.05$ s. |
| $E_s$, $R_s$, $G_l$ | Source voltage (V), source resistance (ohm), and load conductance (siemens). |
| $u$, $g$ | Load command (1 here) and effective conductance (siemens). |
| $V$, $I$ | Physical bus voltage (V) and current (A). |
| $d_l$, $k_l$ | Dimensionless load damage and sensitivity, 3.5–4.5 inverse volt-seconds. |
| $v$, $i$ | Measured voltage (V) and current (A), including sensor error. |
| $\hat V$, $\hat I$ | MBD forward predictions of voltage (V) and current (A). |
| $\hat I_S$, $\hat V_L$ | MBD backward reconstructions of source current (A) and load voltage (V). |
| $a$, $c$ | Candidate/current configuration: 0=S1/L1, 1=S1/L2, 2=S2/L1, 3=S2/L2. |
| $w$ | Joint component-state hypothesis, ordered S1, S2, L1, L2; 16 possibilities. |
| $x$, $\theta$, $p_\theta(w\mid x)$ | The 32-sample telemetry window, network weights, and learned hypothesis probability. |
| $\pi_a$ | Scallop recommendation probability for configuration $a$. |
| $y_a$ | Service at 5 s after choosing configuration $a$ at 2.5 s; 0 or 1. |
| $n_a$, $C_a$ | Number of components changed by configuration $a$ and its realized failure-and-switching cost. |
| $m_a$ | 1 for a minimum-change surviving configuration, otherwise 0. |
| $\mathcal L$ | Negative-log survival-and-minimal-change training loss. |

## 2. Candidate system: switchable power supplies and loads

Two supplies (`S1`, `S2`) can each power either load (`L1`, `L2`). Start on `S1/L1`; the other components are healthy spares. Only one pair operates at a time. Simulate **5 s**, choose **one configuration at 2.5 s**, and hold it until the end. Both backends receive the latest **32 samples** and use the same Scallop recovery program. Changing connections interrupts service for 0.10 s.

Survival means service is present at 5 s. Count individual component changes: holding costs zero changes, replacing one component costs one, and replacing both costs two. Service availability is not a training objective in this study.

### 2.1 Justification and expected behavior

This system separates **what has failed** from **what causes further failures**. Four components keep the physical equations and recovery choices easy to inspect.

- **Nominal with mismatch:** electrical variation and sensor error alter telemetry without damage. Retaining `S1/L1` provides survival with no changes.
- **Localized load fault:** L1 opens while S1 stays healthy. `S1/L2` restores service with one change; replacing the supply too is unnecessary.
- **Cascading supply fault:** short S1 voltage bursts accumulate load damage. Before L1 fails, `S2/L1` preserves it with one change. After L1 fails, `S2/L2` restores service with two changes. `S1/L2` exposes the spare to the same damage and loses service before the endpoint.

Choose fault onsets and damage rates so the initiating fault is active before the decision and a fresh load on hazardous S1 fails within the remaining 2.5 s. The outcome interval exposes the consequence of the selected supply; no further recovery action is allowed.

### 2.2 Where MBD struggles

The baseline uses fixed nominal source/load constraints, residual tolerances, and three-sample fault confirmation. It has no damage-accumulation or propagation model.

- **It identifies the failed load, not the persistent cause.** The same open-circuit constraint violation appears in localized and cascading cases. A load-only diagnosis keeps S1 connected and exposes L2 to recurrence [1, Sections 3.3 and 3.5].
- **Its persistence rule rejects the short supply bursts.** Individual voltage samples violate the source constraint, but one-sample pulses do not meet three-consecutive-sample confirmation. MBD does not combine repeated separated bursts into a damage mechanism.
- **Model mismatch sets the sensitivity tradeoff.** Nominal parameter and sensor variation require residual tolerances. Those instantaneous bounds do not represent cumulative stress or identify the cause of later failure.

### 2.3 How NSP addresses these gaps

- **Recognize the telemetry pattern.** Use burst amplitude, repetition, and load current within the recent window to distinguish a safe supply with a failed load from a hazardous supply.
- **Learn from alternative recovery outcomes.** For the same observed history, measure the consequence of all four configurations. Survival under supply replacement and recurrence under load-only replacement provide the training signal without component-fault labels.
- **Train the recovery recommendation directly.** Scallop maps component hypotheses to configurations. The loss penalizes probability assigned to failing or unnecessarily disruptive configurations, and its gradient passes through those rules into the diagnostic network [2, 3].

This study has one action. It does not update the diagnosis after seeing that action's outcome within the same episode; outcomes train the network across scenarios.

### 2.4 Simulation model

Keep named functions for nominal source voltage, each fault behavior, the electrical connection, and Euler damage integration. The electrical and damage equations are

$$g=G_lu,\qquad V=\frac{E_s}{1+R_sg},\qquad I=gV,$$
$$d_l(t+\Delta t)=d_l(t)+k_l\max(V-25,0)\Delta t.$$

A failed load has zero effective conductance and permanently loses service. Damage starts at zero, reaches failure at one, and stops accumulating when the load is disconnected or its voltage is below 25 V. Preserve damage across a connection change and reset it between scenarios. Add sensor noise and bias after the physical update.

Use 24 V sources, resistance 0.45–0.65 ohm, conductance 0.125–0.155 siemens, and the sensitivity range in the symbol table. Normal ripple is 0.08–0.18 V at 2 Hz. Healthy-source voltage stays below the damage threshold. Source resistance, conductance, ripple, and sensor errors vary with the same distributions across fault cases.

The 32-sample averaged-voltage monitor and instantaneous low-current monitor remain explanatory telemetry. Both diagnostic backends receive raw voltage/current samples, not just monitor flags. The baseline's confirmation rule operates on its own forward/backward constraint residuals.

### 2.5 Fault cases

- **Cascading:** add 5.5–6.5 V to S1 for one 0.05 s step every 0.35–0.45 s, starting at a random time in 0.25–2.0 s. Load failures emerge from accumulated damage; S2 remains safe.
- **Localized:** permanently open L1 at a random time in 0.25–2.0 s; both supplies remain healthy.
- **Nominal:** inject no fault. All components remain healthy despite parameter and sensor variation.

### 2.6 Data collection and execution speed

- **Training data:** one history and four measured endpoint outcomes per scenario. Batch scenarios and candidate configurations along NumPy array dimensions, retaining an explicit time loop and the same component functions used in individual episodes. Use matched parameters and noise before branching at 2.5 s.
- **Inputs:** normalize ten observed channels once: voltage, current, command, selected supply/load indicators, power state, switching state, and time since switching. Keep the last 32 samples. Do not provide fault case, onset, service truth, damage, or hidden health to a backend.
- **Execution:** run the trained network and Scallop only once per episode. Keep small inference queries on the CPU; use a GPU for batched training when available. Avoid per-sample DataFrame construction, variable-length sequence packing, and repeated transfers of history tensors.
- **Evaluation:** run 64 held-out scenarios with both backends, matching physical parameters and noise. Report endpoint survival, component changes, realized two-term cost, and unnecessary supply replacements. The notebook is the evaluation artifact; its live controls use the same one-decision premise.

## 3. MBD baseline: constraint suspension

Use measured telemetry and fixed nominal component equations. The forward pass is

$$\hat V=24-0.55i,\qquad \hat I=0.14uv,$$

and the backward pass is

$$\hat I_S=(24-v)/0.55,\qquad \hat V_L=i/(0.14u).$$

Estimate residual tolerances from nominal training histories, then scale them through the inverse equations. These passes check the same constraints, not independent evidence. Check only powered observations with positive command.

Find the smallest-by-inclusion constraint suspensions that explain observed violations. Three consecutive diagnoses involving a component confirm its fault; the 32-sample decision window provides those samples. Directly measured component constraints give one minimal diagnosis in this system. Assign probability one to its joint component state, treating unsuspended components as nominal. Feed that belief to the same Scallop program as NSP.

## 4. NSP implementation

**Network.** A one-layer, 32-unit GRU reads a fixed `[32, 10]` input window. Concatenate its final state and a maximum over recurrent states; apply layer normalization to the 64 features, then a linear layer and softmax over 16 hypotheses. Supplies are safe/hazardous; loads are working/failed. The outputs give $p_\theta(w\mid x)$.

**One Scallop recovery program.** Fixed hypothesis tables enumerate component states and a route table lists configurations. For each hypothesis and current configuration, the rules choose a safe supply with a working load, minimizing component changes and breaking remaining ties by action ID. If no working pair exists, hold. The final rule attaches neural belief weights:

```scl
// Each hypothesis contributes its probability to its preferred configuration.
rel recommended(a) = belief(w) and current(c) and best_configuration(w, c, a)
```

The notebook shows the complete annotated rule set, including change counting, candidates, grouped minimum selection, and fallback. `best_configuration` is derived from deterministic hypothesis tables, not thresholded neural probabilities. `recommended` has four differentiable outputs $\pi_a$ summing to one. These are recommendation probabilities, not calibrated survival predictions. Use `diffaddmultprob` and `forward_function` for the shared program.

**Training objective.** The four physical continuations provide $y_a$. Count changes from the current pair to get $n_a$ and define the realized cost $C_a=10(1-y_a)+n_a$. Set $m_a=1$ for every minimum-change surviving configuration and zero otherwise. S2/L2 always survives within the training premise, so this set is nonempty. Train

$$\mathcal L=-10\log\!\left(\sum_a\pi_a y_a\right)-\log\!\left(\sum_a\pi_a m_a\right).$$

The first term rewards support for survival; the second rewards support for the minimum-change survivors. Negative logs keep a strong correction signal when the preferred repair has little probability. For localized L1 failure, S1/L2 and S2/L2 satisfy survival, but only S1/L2 satisfies minimal change. For a cascade with failed L1, both terms favor S2/L2. Nominal operation favors holding.

Average the loss over a minibatch. Its gradient passes directly through Scallop recommendation probabilities into the network. The observed outcomes and minimum-change set remain fixed training targets. No expert action labels, component-fault labels, confidence threshold, or differentiable physical simulator are needed. Evaluation reports physical survival, component changes, and realized cost separately from this log training loss.

**Initial training budget.** Use 256 training, 64 validation, and 64 test scenarios, with one reproducible seed. Each training/validation scenario contributes one history and four outcomes. Use Adam at $10^{-3}$, batches of 64, and at most 500 updates or 120 training seconds. Validate every 50 updates and retain the lowest-validation-loss checkpoint. Display a progress bar and actual stage timings. Encode histories once; keep the full training input tensor on the GPU. Transfer batched beliefs to CPU Scallop and compute the loss there, preserving gradients.

**Execution.** Both backends use the same rules. At 2.5 s, command the highest recommendation probability; exact probability ties use fewer component changes and then action ID. Hold that configuration through 5 s. There are no additional eligibility filters, action-persistence guards, or later interventions. A CPU copy of the trained network serves evaluation and the interactive panel.

**Limits.** One-decision training targets this operating condition. Repeated decisions require representative histories from repeated-decision episodes. Outcome-only training does not uniquely identify or calibrate every latent diagnosis.

## 5. MBD weaknesses and open challenges in the literature

Scope: classical consistency-based MBD [1] and model-based dynamical/process FDI [4, 5].

- **Model construction and upkeep:** detailed models require expert knowledge and substantial effort to build and maintain. [5, Section 1]
- **Mismatch versus sensitivity:** noise, disturbances, and missing dynamics resemble faults. Filtering them out also removes evidence of small faults. [4, Section 3]
- **Ambiguity:** different faults can produce the same measurements. Distinguishing them requires new sensing or informative actions, not just better inference. [4, Sections 4 and 4.2]
- **Search cost:** possible fault sets and modes grow combinatorially, making exhaustive diagnosis expensive. [1, Sections 2 and 3]
- **Continuous/discrete interactions:** combining physical dynamics with discrete modes and switches complicates modeling and inference. [1, Section 3.2]
- **Missing propagation:** identifying the failed part without its upstream cause leaves replacement parts exposed to the same damage. [1, Section 3.3]
- **Limited degradation information:** binary health labels do not describe severity, remaining performance, or progression toward failure. [1, Section 3.4]
- **Coverage versus detail:** nominal-only models avoid listing fault modes but give less diagnostic detail. Explicit fault models require a representative catalogue and more computation. [1, Sections 2 and 3.12]
- **Actionable explanations:** a suspect list alone does not explain the operational impact or what to inspect next. [1, Sections 3.1 and 3.11]

This study targets incomplete propagation, sensitivity under mismatch, and ambiguity through the mechanisms in Sections 2.2–2.3.

## References

1. Pill, I., and de Kleer, J. (2024). [Challenges for Model-Based Diagnosis](https://doi.org/10.4230/OASIcs.DX.2024.6). DX 2024. Research challenges in classical MBD.
2. Li, Z., Huang, J., and Naik, M. (2023). [Scallop: A Language for Neurosymbolic Programming](https://arxiv.org/html/2304.04812). PLDI 2023. Declarative reasoning, provenance, and end-to-end learning.
3. Manhaeve, R., et al. (2018). [DeepProbLog: Neural Probabilistic Logic Programming](https://proceedings.neurips.cc/paper/2018/file/dc5d637ed5e62c36ecb73b654b05ba2a-Paper.pdf). NeurIPS 2018. Learning neural predicates from downstream query labels.
4. Sheikhi, M. A., Gleizer, G. de A., Keviczky, T., and Mohajerin Esfahani, P. (2026). [Fault Diagnosis in Dynamical Systems: Geometric Interpretation and Tractable Algorithms](https://doi.org/10.1146/annurev-control-030123-015422). Annual Review of Control, Robotics, and Autonomous Systems, 9, 147–179. Recent survey of detectability, robust diagnosis, and active input design. [Open PDF](https://mohajerinesfahani.github.io/Publications/journal/2025/survey_FDI.pdf).
5. Li, W., Li, H., Gu, S., and Chen, T. (2020). [Process fault diagnosis with model- and knowledge-based approaches: Advances and opportunities](https://doi.org/10.1016/j.conengprac.2020.104637). Control Engineering Practice, 105, 104637. Complementary process-industry survey of modeling and deployment challenges. [Open manuscript](https://openresearch.surrey.ac.uk/view/pdfCoverPage?download=true&filePid=13141339880002346&instCode=44SUR_INST).
