"""Batched, simulator-only thermal pulses and local bearing drag for the RWA study."""

import numpy as np
from syssim.fault import TransformFault


class RWAStudyFault(TransformFault):
    """Apply independent episode profiles through ordinary syssim fault targets.

    A continuously scheduled transform writes zero outside each pulse, so clearing
    heat does not depend on the mutable parameter automatically resetting. The
    plant's accumulated damage remains independent of this fault's active flag.
    """

    def __init__(self, target, *, starts, durations, amplitudes, dt, name):
        """Store episode-by-pulse arrays; broadcast one realization to both actions."""
        super().__init__(name=name, targets=[target])
        self.starts = np.asarray(starts)
        self.durations = np.asarray(durations)
        self.amplitudes = np.asarray(amplitudes)
        self.dt = dt

    def transform(self, value, *, context, target):
        """Return primary-wheel forcing over [time-dt, time), leaving backup healthy."""
        left = round(context.time - self.dt, 10)
        active = (left >= self.starts) & (left < self.starts + self.durations)
        primary = (active * self.amplitudes).sum(axis=-1)
        result = np.zeros((len(primary), 1, 2))
        result[:, 0, 0] = primary
        return result
