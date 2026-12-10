"""Transactional model state and explicit initialization for differential diagnosis."""

from copy import deepcopy


_STRUCTURE = frozenset({"i", "o", "p", "config", "_config", "_system", "_name", "_period"})


def capture_runtime(node):
    """Copy runtime attributes without copying graph links or immutable configuration."""
    return _copy_runtime(node, {key: value for key, value in vars(node).items() if key not in _STRUCTURE})


def _copy_runtime(node, values):
    """Preserve structural references, including the receiver of bound callbacks."""
    memo = {id(node): node}
    memo.update({id(value): value for key, value in vars(node).items() if key in _STRUCTURE})
    return deepcopy(values, memo)


def restore_runtime(node, snapshot):
    """Restore runtime attributes, including removal of speculative new attributes."""
    for key in set(vars(node)) - _STRUCTURE:
        delattr(node, key)
    vars(node).update(_copy_runtime(node, snapshot))


class DiagnosisStateMixin:
    """Opt differential models into initialization, rollback, and held-input timing.

    The default snapshot includes all ordinary runtime attributes, including clocks,
    RNGs, and inverse history. Override capture/restore together for other storage.
    Configuration and topology must remain immutable during model evaluation.
    """

    def capture_diagnosis_state(self):
        """Capture independent copies of model state and forward/reverse history."""
        return capture_runtime(self)

    def restore_diagnosis_state(self, snapshot):
        """Restore a previously captured model state without advancing time."""
        restore_runtime(self, snapshot)

    def initialize_diagnosis(self, time, state=None):
        """Seed an explicitly trusted state, or start model-specific telemetry warm-up.

        Subclasses with additional integration clocks should override this method
        and call the base implementation. A trusted state still needs input history.
        """
        self._diagnosis_ready = state is not None
        self._diagnosis_time = float(time)
        if state is not None:
            self.state = deepcopy(state)

    def prepare_diagnosis(self, time, inputs, outputs) -> bool:
        """Consume a warm-up frame; override to initialize state from telemetry.

        Input/output mappings contain available values inferred without this node.
        Return true once state at ``time`` is usable. No default estimator is assumed.
        """
        return False

    def diagnosis_input_time(self, time) -> float:
        """Return the timestamp of the held input for the interval ending at time."""
        return self._diagnosis_time

    def commit_diagnosis_history(self, time, inputs, outputs):
        """Commit history once after ordinary prediction; overrides may retain more data."""
        self._diagnosis_time = float(time)
