"""State-triggered cascade events that observe consequences without injecting them."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from syssim.core import Fault, FaultContext
from syssim.fault import FaultMetadata, FaultSchedule


class EndogenousCascadeEvent(Fault):
    """Log a downstream state event without mutating the simulated spacecraft."""

    def __init__(
        self,
        name: str,
        predicate: Callable[[dict], bool],
        *,
        start_time_s: float = 0.0,
        duration_s: float = float("inf"),
    ):
        super().__init__(name=name, targets=())
        self._predicate = predicate
        self.schedule = FaultSchedule(start_time_s=start_time_s, duration_s=duration_s)
        self.metadata = FaultMetadata(
            family="endogenous_attitude_control_cascade",
            source_keys=("jaxa_hitomi_2016",),
            parameters={"start_time_s": start_time_s, "duration_s": duration_s},
        )

    def trigger(self, context: FaultContext) -> bool:
        return bool(
            self.schedule.active_at(context.time) and self._predicate(context.samples)
        )

    def mutate(self, context: FaultContext) -> None:
        del context


def sample_vector(samples: dict, key: str) -> np.ndarray | None:
    sample = samples.get(key)
    if sample is None or sample.value is None:
        return None
    try:
        value = np.asarray(sample.value, dtype=float)
    except (TypeError, ValueError):
        return None
    return value if np.all(np.isfinite(value)) else None


def wheel_momentum_event(
    threshold_rad_s: float = 500.0,
    *,
    start_time_s: float = 0.0,
    duration_s: float = float("inf"),
) -> EndogenousCascadeEvent:
    def predicate(samples: dict) -> bool:
        speeds = [sample_vector(samples, f"wheel_{index}.omega") for index in range(4)]
        return bool(
            all(value is not None for value in speeds)
            and max(abs(float(value.reshape(-1)[0])) for value in speeds)
            >= threshold_rad_s
        )

    return EndogenousCascadeEvent(
        "cascade_wheel_momentum_growth",
        predicate,
        start_time_s=start_time_s,
        duration_s=duration_s,
    )


def pointing_loss_event(
    threshold: float = 0.1,
    *,
    start_time_s: float = 0.0,
    duration_s: float = float("inf"),
) -> EndogenousCascadeEvent:
    def predicate(samples: dict) -> bool:
        error = sample_vector(samples, "controller.q_err")
        return bool(error is not None and np.linalg.norm(error) >= threshold)

    return EndogenousCascadeEvent(
        "cascade_pointing_loss",
        predicate,
        start_time_s=start_time_s,
        duration_s=duration_s,
    )
