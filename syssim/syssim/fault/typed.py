"""Typed reusable fault models for syssim systems."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, TypeAlias

import numpy as np

from syssim.core import Fault, FaultContext, InputPort, NodeParameter, NodeSystem, OutputPort
from syssim.core.port import copy_stored_value
from syssim.fault.utility import nan_like, zero_like

FaultTarget: TypeAlias = InputPort[Any] | OutputPort[Any] | NodeParameter[Any]
DropoutMode = Literal["nan", "zero", "none", "value"]
DeadRegionMode = Literal["dead", "hot", "saturated"]


@dataclass(frozen=True)
class FaultMetadata:
    """Human-readable provenance attached to a reusable fault."""

    family: str
    description: str = ""
    source_keys: tuple[str, ...] = ()
    parameters: dict[str, Any] = field(default_factory=dict)


@dataclass
class FaultSchedule:
    """Rectangular fault schedule with optional occurrence sampling."""

    start_time_s: float = 0.0
    duration_s: float = float("inf")
    occurrence: float = 1.0

    def __post_init__(self) -> None:
        if self.duration_s < 0.0:
            raise ValueError("Fault duration_s must be nonnegative")
        if not 0.0 <= self.occurrence <= 1.0:
            raise ValueError("Fault occurrence must be in [0, 1]")

    def active_at(self, time_s: float, *, occurs: bool = True) -> bool:
        """Return whether the schedule is active at ``time_s``."""
        end_time = self.start_time_s + self.duration_s
        return bool(occurs and self.start_time_s <= time_s and time_s < end_time - 1e-12)

    def realize_occurrence(self) -> bool:
        """Sample whether this schedule occurs for the current run."""
        if self.occurrence >= 1.0:
            return True
        if self.occurrence <= 0.0:
            return False
        return bool(np.random.choice([True, False], p=[self.occurrence, 1.0 - self.occurrence]))


@dataclass
class IntermittentSchedule(FaultSchedule):
    """Periodic active windows within a rectangular schedule."""

    period_s: float = 1.0
    duty_cycle: float = 0.5
    phase_s: float = 0.0

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.period_s <= 0.0:
            raise ValueError("Intermittent period_s must be positive")
        if not 0.0 <= self.duty_cycle <= 1.0:
            raise ValueError("Intermittent duty_cycle must be in [0, 1]")

    def active_at(self, time_s: float, *, occurs: bool = True) -> bool:
        """Return whether the intermittent schedule is active at ``time_s``."""
        if not super().active_at(time_s, occurs=occurs):
            return False
        if self.duty_cycle <= 0.0:
            return False
        if self.duty_cycle >= 1.0:
            return True
        elapsed = (time_s - self.start_time_s - self.phase_s) % self.period_s
        return elapsed < self.period_s * self.duty_cycle


class ScheduledFault(Fault):
    """Fault base class with reusable timing and metadata."""

    def __init__(
        self,
        *,
        name: str | None = None,
        schedule: FaultSchedule | None = None,
        targets: Iterable[FaultTarget] | None = None,
        metadata: FaultMetadata | None = None,
        enabled: bool = True,
    ):
        super().__init__(name=name, targets=targets, enabled=enabled)
        self.schedule = schedule or FaultSchedule()
        self.metadata = metadata or FaultMetadata(family=self.__class__.__name__)
        self._occurs = False

    def initialize(self) -> None:
        """Reset fault state and realize occurrence for a new run."""
        super().initialize()
        self._occurs = self.schedule.realize_occurrence()

    def trigger(self, context: FaultContext) -> bool:
        """Return whether the configured schedule is active."""
        return self.schedule.active_at(context.time, occurs=self._occurs)


class TransformFault(ScheduledFault):
    """Base class for faults that transform target values."""

    def mutate(self, context: FaultContext) -> None:
        """Apply ``transform`` to each active target."""
        for target in context.targets:
            sample = context.read(target)
            context.write(target, self.transform(sample.value, context=context, target=target), sample_time=sample.time)

    def transform(self, value: Any, *, context: FaultContext, target: FaultTarget) -> Any:
        """Return the mutated value for one target."""
        raise NotImplementedError


class LossOfEffectivenessFault(TransformFault):
    """Multiply a numeric target by an effectiveness factor."""

    def __init__(self, effectiveness: float, **kwargs):
        self.effectiveness = float(effectiveness)
        super().__init__(**kwargs)

    def transform(self, value: Any, *, context: FaultContext, target: FaultTarget) -> Any:
        return np.asarray(value) * self.effectiveness if isinstance(value, np.ndarray) else value * self.effectiveness


_UNSET = object()


class StuckValueFault(TransformFault):
    """Hold each target at a configured value or its first active value."""

    def __init__(self, value: Any = _UNSET, **kwargs):
        self.value = value
        self._held_by_target: dict[int, Any] = {}
        super().__init__(**kwargs)

    def initialize(self) -> None:
        super().initialize()
        self._held_by_target.clear()

    def transform(self, value: Any, *, context: FaultContext, target: FaultTarget) -> Any:
        if self.value is not _UNSET:
            return copy_stored_value(self.value)
        key = id(target)
        if key not in self._held_by_target:
            self._held_by_target[key] = copy_stored_value(value)
        return copy_stored_value(self._held_by_target[key])


class BiasDriftFault(TransformFault):
    """Add a time-linear drift to a numeric target."""

    def __init__(self, drift_rate: Any, initial_offset: Any = 0.0, **kwargs):
        self.drift_rate = np.asarray(drift_rate, dtype=float) if isinstance(drift_rate, (list, tuple, np.ndarray)) else drift_rate
        self.initial_offset = (
            np.asarray(initial_offset, dtype=float) if isinstance(initial_offset, (list, tuple, np.ndarray)) else initial_offset
        )
        self._base_by_target: dict[int, Any] = {}
        super().__init__(**kwargs)

    def initialize(self) -> None:
        super().initialize()
        self._base_by_target.clear()

    def transform(self, value: Any, *, context: FaultContext, target: FaultTarget) -> Any:
        key = id(target)
        if key not in self._base_by_target:
            self._base_by_target[key] = copy_stored_value(value)
        elapsed = max(0.0, context.time - self.schedule.start_time_s)
        return self._base_by_target[key] + self.initial_offset + self.drift_rate * elapsed


class ScaleFault(TransformFault):
    """Write ``base * scale + offset`` while active."""

    def __init__(self, scale: Any = 1.0, offset: Any = 0.0, **kwargs):
        self.scale = np.asarray(scale, dtype=float) if isinstance(scale, (list, tuple, np.ndarray)) else scale
        self.offset = np.asarray(offset, dtype=float) if isinstance(offset, (list, tuple, np.ndarray)) else offset
        self._base_by_target: dict[int, Any] = {}
        super().__init__(**kwargs)

    def initialize(self) -> None:
        super().initialize()
        self._base_by_target.clear()

    def transform(self, value: Any, *, context: FaultContext, target: FaultTarget) -> Any:
        key = id(target)
        if key not in self._base_by_target:
            self._base_by_target[key] = copy_stored_value(value)
        return self._base_by_target[key] * self.scale + self.offset


class IntermittentDropoutFault(TransformFault):
    """Replace active target values according to an intermittent schedule."""

    def __init__(self, mode: DropoutMode = "nan", value: Any = None, **kwargs):
        self.mode = mode
        self.value = value
        super().__init__(**kwargs)

    def transform(self, value: Any, *, context: FaultContext, target: FaultTarget) -> Any:
        if self.mode == "nan":
            return nan_like(value)
        if self.mode == "zero":
            return zero_like(value)
        if self.mode == "none":
            return None
        if self.mode == "value":
            return copy_stored_value(self.value)
        raise ValueError(f"Unsupported dropout mode {self.mode!r}")


class DeadRegionImageFault(TransformFault):
    """Apply dead, hot, or saturated rectangular/column regions to image arrays."""

    def __init__(
        self,
        *,
        rectangle: tuple[int, int, int, int] | None = None,
        columns: tuple[int, ...] = (),
        mode: DeadRegionMode = "dead",
        fill_value: float | int | None = None,
        **kwargs,
    ):
        self.rectangle = rectangle
        self.columns = columns
        self.mode = mode
        self.fill_value = fill_value
        super().__init__(**kwargs)

    def transform(self, value: Any, *, context: FaultContext, target: FaultTarget) -> Any:
        if value is None:
            return None
        image = np.array(value, copy=True)
        fill = self._fill_for(image)
        if self.rectangle is not None:
            y0, y1, x0, x1 = self.rectangle
            image[y0:y1, x0:x1, ...] = fill
        for col in self.columns:
            image[:, col, ...] = fill
        return image

    def _fill_for(self, image: np.ndarray) -> float | int:
        if self.fill_value is not None:
            return self.fill_value
        if self.mode == "dead":
            return 0
        if self.mode == "hot":
            return 255 if np.issubdtype(image.dtype, np.integer) else 1.0
        if self.mode == "saturated":
            if np.issubdtype(image.dtype, np.integer):
                return int(np.iinfo(image.dtype).max)
            return 1.0
        raise ValueError(f"Unsupported dead-region mode {self.mode!r}")


class CorrelatedFaultGroup(ScheduledFault):
    """Apply multiple child faults under a shared hidden trigger."""

    def __init__(self, children: Iterable[Fault], **kwargs):
        self.children = tuple(children)
        targets: list[FaultTarget] = []
        for child in self.children:
            targets.extend(child.targets)
        super().__init__(targets=targets, **kwargs)

    def initialize(self) -> None:
        super().initialize()
        for child in self.children:
            child.initialize()

    def mutate(self, context: FaultContext) -> None:
        for child in self.children:
            child_targets = [target for target in context.targets if target in child.targets]
            if child_targets:
                child.mutate(FaultContext(context.system, child, context.time, child_targets))


def resolve_fault_targets(system: NodeSystem, paths: Iterable[str]) -> list[FaultTarget]:
    """Resolve ``node.attr`` paths to ports or parameters."""
    available: dict[str, FaultTarget] = {}
    for node in system.nodes:
        for target in (*node.iter_ports(), *node.iter_parameters()):
            available[target.full_name] = target

    resolved: list[FaultTarget] = []
    for path in paths:
        if path not in available:
            choices = ", ".join(sorted(available))
            raise KeyError(f"Unknown fault target {path!r}. Available targets: {choices}")
        resolved.append(available[path])
    return resolved
