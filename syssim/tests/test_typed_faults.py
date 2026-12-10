"""Tests for typed reusable fault models."""

from dataclasses import dataclass

import numpy as np

from syssim.core import EmptySpec, InputPort, Node, NodeParameter, NodeSystem, OutputPort, input_port, output_port, parameter
from syssim.fault import (
    CorrelatedFaultGroup,
    DeadRegionImageFault,
    FaultSchedule,
    IntermittentDropoutFault,
    IntermittentSchedule,
    LossOfEffectivenessFault,
    ScaleFault,
    resolve_fault_targets,
)
from syssim.nodes.source import NodeConstant


@dataclass
class RecorderInputs:
    inp: InputPort[np.ndarray] = input_port(np.ndarray)


class Recorder(Node[RecorderInputs, EmptySpec, EmptySpec, EmptySpec]):
    Inputs = RecorderInputs

    def __init__(self, **kwargs):
        self.times = []
        self.values = []
        super().__init__(**kwargs)

    def update(self, sim_time: float):
        self.times.append(sim_time)
        self.values.append(np.array(self.i.inp.read().value, copy=True))


@dataclass
class ImageOutputs:
    image: OutputPort[np.ndarray] = output_port(np.ndarray, dtype=np.uint8, shape=(4, 4, 3))


class ImageSource(Node[EmptySpec, ImageOutputs, EmptySpec, EmptySpec]):
    Outputs = ImageOutputs

    def update(self, sim_time: float):
        self.o.image.write(np.full((4, 4, 3), 10, dtype=np.uint8), sim_time)


@dataclass
class ParamOutputs:
    y: OutputPort[float] = output_port(float)


@dataclass
class ParamSpec:
    a: NodeParameter[float] = parameter(1.0, value_type=float)
    b: NodeParameter[float] = parameter(2.0, value_type=float)


class ParamNode(Node[EmptySpec, ParamOutputs, ParamSpec, EmptySpec]):
    Outputs = ParamOutputs
    Parameters = ParamSpec

    def update(self, sim_time: float):
        self.o.y.write(self.p.a.value + self.p.b.value, sim_time)


def test_loss_of_effectiveness_fault_has_rectangular_schedule():
    source = NodeConstant(np.array([2.0]), sample_period=0.1, name="source")
    recorder = Recorder(sample_period=0.1, name="recorder")
    source.o.constant_out >> recorder.i.inp
    fault = LossOfEffectivenessFault(
        0.25,
        name="loe",
        schedule=FaultSchedule(start_time_s=0.1, duration_s=0.2),
        targets=[source.o.constant_out],
    )
    system = NodeSystem()
    system.add_node(source)
    system.add_node(recorder)
    system.add_faults(fault)

    system.simulate(t_f=0.4, dt=0.1)

    by_time = {round(t, 1): float(v[0]) for t, v in zip(recorder.times, recorder.values)}
    assert by_time[0.0] == 2.0
    assert by_time[0.1] == 0.5
    assert by_time[0.2] == 0.5
    assert by_time[0.3] == 2.0


def test_intermittent_dropout_fault_periodically_replaces_values():
    source = NodeConstant(np.array([1.0]), sample_period=0.1, name="source")
    recorder = Recorder(sample_period=0.1, name="recorder")
    source.o.constant_out >> recorder.i.inp
    fault = IntermittentDropoutFault(
        name="dropout",
        mode="nan",
        schedule=IntermittentSchedule(start_time_s=0.0, duration_s=0.31, period_s=0.2, duty_cycle=0.25),
        targets=[source.o.constant_out],
    )
    system = NodeSystem()
    system.add_node(source)
    system.add_node(recorder)
    system.add_faults(fault)

    system.simulate(t_f=0.4, dt=0.1)

    by_time = {round(t, 1): v for t, v in zip(recorder.times, recorder.values)}
    assert np.isnan(by_time[0.0][0])
    assert by_time[0.1][0] == 1.0
    assert np.isnan(by_time[0.2][0])
    assert by_time[0.3][0] == 1.0


def test_resolve_fault_targets_supports_ports_and_parameters():
    node = ParamNode(name="param_node")
    system = NodeSystem()
    system.add_node(node)

    targets = resolve_fault_targets(system, ["param_node.y", "param_node.a"])

    assert targets == [node.o.y, node.p.a]


def test_dead_region_image_fault_mutates_rectangles_and_columns_with_strict_types():
    source = ImageSource(sample_period=0.1, name="camera")
    fault = DeadRegionImageFault(
        name="dead_region",
        rectangle=(1, 3, 1, 3),
        columns=(0,),
        mode="dead",
        schedule=FaultSchedule(start_time_s=0.0, duration_s=1.0),
        targets=[source.o.image],
    )
    system = NodeSystem(strict_types=True)
    system.add_node(source)
    system.add_faults(fault)

    samples = system.step(0.1)

    image = samples["camera.image"].value
    assert image[:, 0, :].sum() == 0
    assert image[1:3, 1:3, :].sum() == 0
    assert image[0, 1, 0] == 10


def test_correlated_fault_group_applies_children_under_shared_trigger():
    node = ParamNode(name="param_node")
    group = CorrelatedFaultGroup(
        [
            ScaleFault(scale=3.0, schedule=FaultSchedule(), targets=[node.p.a]),
            ScaleFault(scale=4.0, schedule=FaultSchedule(), targets=[node.p.b]),
        ],
        name="common_cause",
        schedule=FaultSchedule(start_time_s=0.0, duration_s=1.0),
    )
    system = NodeSystem()
    system.add_node(node)
    system.add_faults(group)

    samples = system.step(0.1)

    assert samples["param_node.y"].value == 11.0
