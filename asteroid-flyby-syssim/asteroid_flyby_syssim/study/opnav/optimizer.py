"""Common bounded continuous search; no renderer is consulted at inference.

DS1 offset targets around attenuating optics (JPL DS1 Navigation, section 5.2.3):
https://descanso.jpl.nasa.gov/DPSummary/DS1_Navigation_Primary.pdf.
The Sobol/compass search is a research design, not reconstructed flight code.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.stats import qmc


@dataclass
class Prediction:
    """Predicted performance; risk must be checked against independent outcomes."""
    error: float
    risk: float
    travel: float = 0.
    unavailable: float = 0.
    feasible: bool = True
    violation: float = 0.
    details: dict = field(default_factory=dict)

    @property
    def objective(self):
        """Combine normalized squared error with small operational costs."""
        return float(self.error+.05*self.travel+.10*self.unavailable)


def sample_placements(width, current, power=6, seed=4101):
    """Return identical Sobol positions, current placement, and detector center."""
    points = qmc.Sobol(2, scramble=True, seed=seed).random_base2(power)*(width-1)
    return np.vstack((np.asarray(current, float), np.full(2, (width-1)/2), points))


def ranking(p, point, current, risk_limit=.05):
    """Order feasibility, risk admissibility, accuracy, and deterministic ties."""
    tie = (float(np.linalg.norm(point-current)), *map(float, point))
    if not np.isfinite([p.error, p.risk, p.travel, p.unavailable, p.violation]).all():
        return (3, np.inf, np.inf, np.inf, *tie)
    if not p.feasible:
        return (2, max(0., p.violation), p.risk, p.objective, *tie)
    if p.risk > risk_limit:
        return (1, p.risk, p.objective, 0., *tie)
    return (0, p.objective, p.risk, 0., *tie)


def optimize_placement(observations, evidence_model, config):
    """Search two floating coordinates with a strict unique-evaluation budget.

    The evaluator's closure contains observations and a predictive evidence
    model, never future frames. Four compass starts share refinement round-robin.
    """
    current = np.asarray(observations.placement, float)
    width, budget = config.width, config.optimizer_budget
    cache, trace = {}, []

    def evaluate(point):
        """Cache a clipped query and charge exactly one unique evaluation."""
        point = np.clip(np.asarray(point, float), 0., width-1.)
        key = tuple(np.round(point, 12))
        if key not in cache:
            if len(cache) >= budget:
                return None
            p = evidence_model(point)
            cache[key] = (point, p)
            trace.append(dict(point=point.tolist(), error=float(p.error), risk=float(p.risk),
                              objective=p.objective, feasible=bool(p.feasible), violation=float(p.violation)))
        return cache[key]

    def rank(item):
        """Use the same ordering during initialization, refinement and selection."""
        return ranking(item[1], item[0], current, config.risk_limit)

    for point in sample_placements(width, current, seed=config.optimizer_seed):
        if evaluate(point) is None:
            break
    starts = sorted(cache.values(), key=rank)[:4]
    steps = [width/8.]*len(starts)
    directions = np.array([(x, y) for x in (-1., 0., 1.) for y in (-1., 0., 1.) if x or y])
    while len(cache) < budget and any(s >= config.optimizer_resolution for s in steps):
        for j, start in enumerate(starts):
            if steps[j] < config.optimizer_resolution:
                continue
            best = start
            for direction in directions:
                item = evaluate(start[0]+steps[j]*direction)
                if item is not None and rank(item) < rank(best):
                    best = item
            if rank(best) < rank(start):
                starts[j] = best
            else:
                steps[j] /= 2.
            if len(cache) >= budget:
                break
    point, prediction = min(cache.values(), key=rank)
    audit = dict(evaluations=len(cache), trace=trace,
                 stop='budget' if len(cache) == budget else 'resolution',
                 risk_limit_unmet=bool(prediction.risk > config.risk_limit),
                 fallback=not prediction.feasible)
    return point.copy(), prediction, audit
