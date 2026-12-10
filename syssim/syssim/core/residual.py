"""Data-specific residual policies used by model-based diagnosis."""

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class Residual:
    """A raw discrepancy and a nonnegative score; scores above one disagree."""

    value: Any
    score: float


@dataclass(frozen=True)
class NumericResidual:
    """Compare equally shaped numeric values with symmetric absolute/relative bounds."""

    atol: float = 1e-6
    rtol: float = 0.0

    def __post_init__(self):
        """Reject invalid tolerances before any data are processed."""
        if not np.isfinite([self.atol, self.rtol]).all() or min(self.atol, self.rtol) < 0:
            raise ValueError("Residual tolerances must be finite and nonnegative")

    def __call__(self, left, right) -> Residual:
        """Return the largest elementwise normalized error without broadcasting values."""
        a, b = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
        if a.shape != b.shape or not a.size:
            raise ValueError("Residual values must have the same nonempty shape")
        delta = a - b
        bound = self.atol + self.rtol * np.maximum(np.abs(a), np.abs(b))
        ratio = np.divide(np.abs(delta), bound, out=np.zeros_like(delta), where=bound > 0)
        ratio = np.where((bound == 0) & (delta != 0), np.inf, ratio)
        return Residual(delta, float(np.max(ratio)))


def equality_residual(left, right) -> Residual:
    """Compare categorical values without interpreting their numeric encodings."""
    equal = bool(np.array_equal(left, right))
    return Residual(not equal, 0.0 if equal else float("inf"))


def default_residual(left, right) -> Residual:
    """Use numeric tolerances for numbers and exact equality for other payloads."""
    if np.asarray(left).dtype.kind in "iuf" and np.asarray(right).dtype.kind in "iuf":
        return NumericResidual()(left, right)
    return equality_residual(left, right)


class ResidualMixin:
    """Allow existing input/output ports to carry a pure, replaceable residual policy."""

    residual_policy: Callable[[Any, Any], Residual] | None = None

    def residual(self, left, right) -> Residual:
        """Compare independent values using this port's policy."""
        result = (self.residual_policy or default_residual)(left, right)
        if not isinstance(result, Residual) or np.isnan(result.score) or result.score < 0:
            raise ValueError("A residual policy must return Residual with a nonnegative score")
        return result
