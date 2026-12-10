"""Finite tracking/reacquisition rules and exclusive-history aggregation.

JPL's Borrelly planning motivates bounded reacquisition before the encounter:
https://www.jpl.nasa.gov/nmp/ds1/arch/mrlog70.html (29 July 2001).
Eight slots and five search attempts are research assumptions. Each complete
history carries its probability once, avoiding duplicated evidence in proofs.
"""
from functools import lru_cache
import numpy as np
import torch

WORLDS = ((np.arange(256)[:, None] >> np.arange(8)) & 1).astype(bool)
SEARCH_OFFSETS = np.array([[0., 0.], [-.5, 0.], [.5, 0.], [0., -.5], [0., .5]])


def advance_tracker(state, accepted):
    """Advance (mode, misses, search hits, attempts) once per acquisition.

    Mode 0 tracks, 1 searches, and 2 has exhausted recovery. A first search hit
    holds its location for confirmation instead of moving the target away.
    """
    mode, misses, hits, attempts = map(int, state)
    if mode == 2:
        return (2, 0, 0, attempts)
    if mode == 0:
        return (0, 0, 0, 0) if accepted else ((1, 0, 0, 0) if misses else (0, 1, 0, 0))
    attempts += 1
    if accepted and hits:
        return (0, 0, 0, 0)
    if attempts >= 5:
        return (2, 0, 0, attempts)
    return (1, 0, int(accepted), attempts)


def history_states(bits):
    """Return pre-slot states and completion of the critical imaging interval."""
    state, states, critical = (0, 0, 0, 0), [], 0
    for k, bit in enumerate(bits):
        states.append(state)
        accepted = bool(bit and state[0] != 2)
        critical += int(k >= 6 and accepted)
        state = advance_tracker(state, accepted)
    return np.asarray(states), bool(critical == 2 and state[0] != 2)


RULES = r'''
type world(i32)
type outcome(i32,i32,i32)
type step(i32,i32)
type transition(i32,i32,i32,i32,i32,i32,i32,i32,i32)
// Begin every history in ordinary tracking; c counts critical observations.
rel state(h,0,0,0,0,0,0) = world(h)
// Only slots 6 and 7 contribute to the required close-approach observations.
// The transition table implements two misses -> search, two hits -> recovered,
// and five unsuccessful search attempts -> exhausted. Impossible acquisitions
// receive zero probability from the numeric settling/freshness/footprint checks.
rel state(h,k+1,s1,m1,g1,a1,c+b*d) = state(h,k,s,m,g,a,c) and step(k,d) and outcome(h,k,b) and transition(s,m,g,a,b,s1,m1,g1,a1)
// An exhausted search cannot be called complete using an old accepted packet.
rel complete(h) = state(h,8,s,_,_,_,c) and c == 2 and s != 2
'''


@lru_cache(maxsize=1)
def symbolic_histories():
    """Compile all state witnesses once and enforce procedural/Scallop parity."""
    import scallopy
    context = scallopy.ScallopContext(provenance='unit')
    context.add_program(RULES)
    context.add_facts('world', [(h,) for h in range(256)])
    context.add_facts('step', [(k, int(k >= 6)) for k in range(8)])
    context.add_facts('outcome', [(h, k, int(b)) for h, row in enumerate(WORLDS) for k, b in enumerate(row)])
    transitions, states, expected = set(), [], []
    for bits in WORLDS:
        row, success = history_states(bits); states.append(row); expected.append(success)
        for state, bit in zip(row, bits):
            if state[0] != 2 or not bit:
                transitions.add((*map(int, state), int(bit), *advance_tracker(state, bit)))
    context.add_facts('transition', sorted(transitions))
    context.run()
    complete = np.zeros(256, bool)
    for (h,) in context.relation('complete'):
        complete[h] = True
    if not np.array_equal(complete, expected):
        raise AssertionError('Procedural and Scallop tracking semantics disagree')
    return np.asarray(states), complete, list(context.relation('state'))


class HistoryPolicy:
    """Differentiate Scallop's exclusive-history completion join."""

    def __init__(self):
        """Attach each history weight exactly once to its proved completion."""
        import scallopy
        _, complete, _ = symbolic_histories()
        context = scallopy.ScallopContext(provenance='diffaddmultprob')
        context.add_program('''
type belief(i32)
type finishes(i32)
// Sum exclusive histories; multiple state proofs never duplicate their weight.
rel retained(0) = belief(h) and finishes(h)
''')
        context.set_non_probabilistic('finishes')
        context.add_facts('finishes', [(int(h),) for h in np.flatnonzero(complete)])
        context.set_input_mapping('belief', list(range(256)))
        self.forward = context.forward_function('retained', [0], dispatch='serial')

    def __call__(self, weights):
        """Return completion support; empirical calibration remains a separate test."""
        return self.forward(belief=weights).squeeze(-1)


def conditional_weights(probability):
    """Multiply probabilities conditional on each prefix, not independent labels."""
    if isinstance(probability, torch.Tensor):
        bits = torch.as_tensor(WORLDS, device=probability.device)
        return torch.where(bits, probability, 1-probability).prod(-1)
    return np.where(WORLDS, probability, 1-probability).prod(-1)


def explain(weights):
    """Return actual rule state witnesses for the three highest-weight histories."""
    _, complete, derivations = symbolic_histories()
    return [dict(history=int(h), weight=float(weights[h]), accepted=WORLDS[h].tolist(),
                 complete=bool(complete[h]), states=[list(x) for x in derivations if x[0] == h])
            for h in np.argsort(weights)[-3:][::-1]]
