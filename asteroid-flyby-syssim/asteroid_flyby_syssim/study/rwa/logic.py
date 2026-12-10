"""Small finite-trace monitors and the shared, annotated Scallop recovery policy.

LTLf motivation: De Giacomo & Vardi (IJCAI 2013). Operators are evaluated on
explicitly completed, closed sample intervals. Online prefixes never assert a
future task outcome. Boolean temporal derivations are separated from weighted
neural hypotheses, so repeated temporal witnesses cannot inflate a probability.
"""

import numpy as np


CONSISTENT, ISOLATED, UNRESOLVED, UNAVAILABLE = range(4)
MODEL_NAMES = ("consistent", "isolated", "unresolved", "unavailable")


def task_success(time, error, speed, config):
    """Monitor G(hard_limits) and F_[0,10] G_[t,end](tracking) after the decision.

    Both endpoints are included, at the simulator integration cadence. A missing,
    nonfinite, empty or truncated trace cannot certify the task. The inner G runs
    through the declared horizon, rather than a short dwell that can later fail.
    """
    time = np.asarray(time)
    error, speed = np.asarray(error), np.asarray(speed)
    if (len(time) == 0 or error.shape != speed.shape or error.ndim != 3
            or error.shape[1] != len(time)):
        raise ValueError("Expected episode/time/action arrays and a nonempty clock")
    expected = np.arange(round((config.duration - config.decision) / config.dt) + 1) * config.dt + config.decision
    if len(time) != len(expected) or not np.allclose(time, expected, rtol=0., atol=1.e-8):
        raise ValueError("Task labels require the entire decision-to-end trace")
    tracking = np.isfinite(error) & (error <= np.deg2rad(config.tracking_limit_deg))
    suffix_good = np.logical_and.accumulate(tracking[:, ::-1], axis=1)[:, ::-1]
    settles = suffix_good[:, time <= config.decision + config.settle_time + 1.e-9].any(axis=1)
    hard = ((error <= np.deg2rad(config.hard_error_deg)) & np.isfinite(speed)
            & (speed <= config.speed_limit)).all(axis=1)
    return hard & settles


# Every rule below is Boolean: multiple proofs have the same truth value as one.
TEMPORAL_RULES = """
type sample(i32, i32, bool, bool, bool, bool, bool)
type previous(i32, i32)
// Record a hot observation now or at an earlier adjacent sample of this prefix.
rel seen_hot(e,t) = sample(e,t,true,_,_,_,_) or (previous(t,p) and seen_hot(e,p))
// A fresh cool sample starts a consecutive run; missing samples cannot start one.
rel cool_run(e,t,1) = sample(e,t,_,true,true,_,_)
// Extend only across adjacent fresh cool samples, capping the run at ten seconds.
rel cool_run(e,t,n+1) = sample(e,t,_,true,true,_,_) and previous(t,p) and cool_run(e,p,n) and n < 10
// Ten consecutive fresh housing observations certify cooling, including both ends.
rel cooled(e,t) = cool_run(e,t,10)
// Earlier heat followed by qualified cooling is context, not a damage diagnosis.
rel hot_then_cooled(e,t) = seen_hot(e,t) and cooled(e,t)
// A fresh, informative wheel isolation starts a confirmation run.
rel bad_run(e,t,1) = sample(e,t,_,_,true,true,_)
// Confirm on three adjacent informative intervals; a quiet or missing interval breaks the run.
rel bad_run(e,t,n+1) = sample(e,t,_,_,true,true,_) and previous(t,p) and bad_run(e,p,n) and n < 3
// A consistent, informative wheel interval starts a requalification run.
rel good_run(e,t,1) = sample(e,t,_,_,true,_,true)
// Requalification also requires three adjacent informative intervals.
rel good_run(e,t,n+1) = sample(e,t,_,_,true,_,true) and previous(t,p) and good_run(e,p,n) and n < 3
// Three consistent intervals and qualified cooling can release retained suspicion.
rel requalified(e,t) = good_run(e,t,3) and cooled(e,t)
// Retain a confirmed isolation until explicit requalification, including quiet periods.
rel impaired(e,t) = bad_run(e,t,3) or (previous(t,p) and impaired(e,p) and not requalified(e,t))
// Retain qualified capability until new confirmed impairment; initial evidence is unavailable.
rel qualified(e,t) = requalified(e,t) or (previous(t,p) and qualified(e,p) and not bad_run(e,t,3))
"""


class TemporalMonitor:
    """Compile temporal rules once and evaluate independent telemetry prefixes."""

    def __init__(self):
        """Load the finite-prefix rules using idempotent unit provenance."""
        import scallopy
        self.base = scallopy.ScallopContext(provenance="unit")
        self.base.add_program(TEMPORAL_RULES)

    def evaluate(self, housing, raw_status, informative, *, fresh=None):
        """Return final model status and inspectable temporal facts for each episode.

        Columns represent 1 Hz ticks starting at zero. NaN measurements and the
        first unavailable balance cannot confirm mechanical health or isolation.
        """
        housing, raw_status = np.asarray(housing), np.asarray(raw_status)
        informative = np.asarray(informative, dtype=bool)
        if housing.shape != raw_status.shape or informative.shape != housing.shape:
            raise ValueError("Temporal evidence arrays must share episode/time axes")
        fresh = np.isfinite(housing) if fresh is None else np.asarray(fresh) & np.isfinite(housing)
        n, ticks = housing.shape
        context = self.base.clone()
        context.add_facts("previous", [(t, t - 1) for t in range(1, ticks)])
        rows = []
        for e in range(n):
            for t in range(ticks):
                valid = bool(fresh[e, t])
                rows.append((e, t, bool(valid and housing[e, t] >= 35.),
                             bool(valid and housing[e, t] < 25.), valid,
                             bool(informative[e, t] and raw_status[e, t] == ISOLATED),
                             bool(informative[e, t] and raw_status[e, t] == CONSISTENT)))
        context.add_facts("sample", rows)
        context.run()
        facts = {name: np.zeros((n, ticks), dtype=bool)
                 for name in ("seen_hot", "cooled", "hot_then_cooled", "impaired", "qualified")}
        for name, array in facts.items():
            for e, t in context.relation(name):
                array[e, t] = True
        status = np.full(n, UNRESOLVED)
        status[facts["qualified"][:, -1]] = CONSISTENT
        status[facts["impaired"][:, -1]] = ISOLATED
        return status, facts


POLICY_RULES = """
type model(i32, i32)
type backup(i32, bool)
type permitted(i32, bool)
type belief(i32)
// Transfer is possible only when the backup is available and reconfiguration is allowed.
rel can_transfer(c) = backup(c,true) and permitted(c,true)
// Confirmed model impairment requests transfer under every neural hypothesis.
rel wants_transfer(c,w) = model(c,1) and (w == 0 or w == 1 or w == 2)
// Learned operational risk can request transfer without a physical-model veto.
rel wants_transfer(c,1) = model(c,_)
// With neither usable neural evidence nor a qualified model, act conservatively.
rel wants_transfer(c,2) = model(c,m) and (m == 2 or m == 3)
// Each exclusive neural world has exactly one route when transfer is permitted.
rel route(c,w,1) = wants_transfer(c,w) and can_transfer(c)
// If transfer is inhibited or is unnecessary, keep the current configuration.
rel route(c,w,0) = model(c,_) and (w == 0 or w == 1 or w == 2) and (not wants_transfer(c,w) or not can_transfer(c))
// Attach the probability once, after all deterministic context and temporal reasoning.
rel recommended(c,a) = belief(w) and route(c,w,a)
"""


class RecoveryPolicy:
    """One differentiable policy shared by A, B and C, conditioned on model facts.

    Model status is a deterministic context, not a second uncertain probability
    multiplied by correlated neural evidence. Neural worlds are usable, risky and
    unavailable. Output weights are recommendation support, not survival odds.
    """

    def __init__(self):
        """Compile all sixteen operational contexts once, including inhibited transfer."""
        import scallopy
        context = scallopy.ScallopContext(provenance="diffaddmultprob")
        context.add_program(POLICY_RULES)
        for name in ("model", "backup", "permitted"):
            rows = []
            for model in range(4):
                for backup in range(2):
                    for permit in range(2):
                        c = model * 4 + backup * 2 + permit
                        value = model if name == "model" else bool(backup if name == "backup" else permit)
                        rows.append((None, (c, value)))
            context.add_facts(name, rows)
        context.set_input_mapping("belief", [0, 1, 2])
        self.forward = context.forward_function("recommended", [(c, a) for c in range(16) for a in range(2)], dispatch="serial")

    def __call__(self, probabilities, model, *, backup=True, permitted=True):
        """Condition normalized exclusive neural worlds on one context per episode."""
        import torch
        values = self.forward(belief=probabilities).reshape(-1, 16, 2)
        model = torch.as_tensor(model, dtype=torch.long, device=values.device)
        backup = torch.as_tensor(backup, dtype=torch.long, device=values.device)
        permitted = torch.as_tensor(permitted, dtype=torch.long, device=values.device)
        index = model * 4 + backup * 2 + permitted
        return values[torch.arange(len(values), device=values.device), index]


def minimum_change_loss(recommendations, success):
    """Train successful recovery and then its least-change successful subset.

    No-success examples indicate a failed physical feasibility gate; excluding
    them here would silently change the task. No hidden bearing-state label is used.
    """
    import torch
    if not bool(success.bool().any(dim=1).all()):
        raise ValueError("Neither candidate action succeeds: physical feasibility gate failed")
    minimal = success.clone()
    minimal[:, 1] *= 1. - success[:, 0]
    useful = (recommendations * success).sum(dim=1).clamp_min(1.e-7)
    least_change = (recommendations * minimal).sum(dim=1).clamp_min(1.e-7)
    return (-10. * torch.log(useful) - torch.log(least_change)).mean()
