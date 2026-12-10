"""Evaluator termination occurs after complete logged ticks, not mid-graph."""

import numpy as np
import pytest

from syssim.core import NodeSystem
from syssim.nodes.source import NodeConstant
from .test_system_logging import Recorder


@pytest.mark.parametrize('batches', [1, 2])
def test_stop_evaluates_after_all_nodes_and_still_finalizes(tmp_path, batches):
    source = NodeConstant(np.array([1.]), name='source')
    recorder = Recorder(name='recorder')
    source.o.constant_out >> recorder.i.inp
    system = NodeSystem()
    system.add_node(source)
    system.add_node(recorder)
    finalized = []
    recorder.finalize = lambda **kwargs: finalized.append(recorder.times[-1])
    checked = []
    def terminal(current):
        assert current is system
        time = source.o.constant_out.read().time
        assert recorder.times[-1] == time  # Downstream node already ran.
        checked.append(time)
        return time >= .2
    system.simulate(1., dt=.1, log_dir=tmp_path, show_progress=False,
                    stop_when=terminal, batches=batches)
    assert checked == [0., .1, .2]*batches
    assert recorder.times == checked
    assert finalized == [.2]*batches
    assert not system._initialized and system._logger is None


@pytest.mark.parametrize('condition', [None, lambda system: False])
def test_absent_or_false_stop_preserves_full_horizon(condition):
    recorder = Recorder(name='recorder')
    system = NodeSystem()
    system.add_node(recorder)
    system.simulate(.5, dt=.1, show_progress=False, stop_when=condition)
    assert recorder.times == [0., .1, .2, .3, .4]
