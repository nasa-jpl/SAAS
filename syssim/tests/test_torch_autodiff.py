from dataclasses import dataclass
from typing import Any

import pytest

from syssim.core import EmptySpec, InputPort, Node, NodeSystem, OutputPort, input_port, output_port
from syssim.nodes.source import NodeConstant

torch = pytest.importorskip("torch")


@dataclass
class SquareInputs:
    u: InputPort[Any] = input_port(Any)


@dataclass
class SquareOutputs:
    y: OutputPort[Any] = output_port(Any)


class Square(Node[SquareInputs, SquareOutputs, EmptySpec, EmptySpec]):
    Inputs = SquareInputs
    Outputs = SquareOutputs

    def update(self, sim_time: float):
        u = self.i.u.read().value
        self.o.y.write(u * u, sim_time)


def test_torch_tensor_autodiff_survives_one_syssim_step():
    x = torch.tensor(3.0, requires_grad=True)
    source = NodeConstant(x, sample_period=0.1, name="source")
    square = Square(sample_period=0.1, name="square")
    source.o.constant_out >> square.i.u
    system = NodeSystem()
    system.add_node(source)
    system.add_node(square)

    samples = system.step(0.1)
    y = samples["square.y"].value
    y.backward()

    assert y.item() == pytest.approx(9.0)
    assert x.grad.item() == pytest.approx(6.0)


def test_connected_ports_share_immutable_tensor_sample():
    x = torch.tensor(3.0, requires_grad=True)
    source = NodeConstant(x, sample_period=0.1, name="source")
    square = Square(sample_period=0.1, name="square")
    source.o.constant_out >> square.i.u
    system = NodeSystem()
    system.add_node(source)
    system.add_node(square)

    system.step(0.1)

    assert source.o.constant_out.read() is square.i.u.read()
