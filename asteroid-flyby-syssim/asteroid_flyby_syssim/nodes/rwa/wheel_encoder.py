"""Reaction-wheel encoder measurement and momentum reconstruction nodes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from syssim.core import (
    EmptySpec,
    InputPort,
    Node,
    NodeParameter,
    OutputPort,
    input_port,
    output_port,
    parameter,
)

from ..common import TETRAHEDRAL_WHEEL_AXES, as_tensor, zeros


@dataclass
class WheelEncoderConfig:
    """Low-order encoder model used by control and diagnosis."""

    sample_period_s: float | None = None
    white_noise_std_rad_s: float = 0.005
    quantization_rad_s: float = 0.01
    bias_rad_s: float = 0.0
    scale_error: float = 0.0
    rng_seed: int | None = 101

    def __post_init__(self) -> None:
        if self.sample_period_s is not None and self.sample_period_s <= 0.0:
            raise ValueError("sample_period_s must be positive")
        if self.white_noise_std_rad_s < 0.0:
            raise ValueError("white_noise_std_rad_s must be nonnegative")
        if self.quantization_rad_s < 0.0:
            raise ValueError("quantization_rad_s must be nonnegative")


@dataclass
class NodeWheelEncoderInputs:
    omega_true: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(1,)
    )


@dataclass
class NodeWheelEncoderOutputs:
    omega_measured: OutputPort[np.ndarray] = output_port(
        np.ndarray, dtype=float, shape=(1,)
    )


@dataclass
class NodeWheelEncoderParameters:
    bias_rad_s: NodeParameter[float] = parameter(0.0, value_type=float)
    scale_error: NodeParameter[float] = parameter(0.0, value_type=float)


class NodeWheelEncoder(
    Node[
        NodeWheelEncoderInputs,
        NodeWheelEncoderOutputs,
        NodeWheelEncoderParameters,
        WheelEncoderConfig,
    ]
):
    """Measure rotor speed without changing the physical wheel state."""

    Inputs = NodeWheelEncoderInputs
    Outputs = NodeWheelEncoderOutputs
    Parameters = NodeWheelEncoderParameters
    Config = WheelEncoderConfig

    def __init__(self, wheel_idx: int, config: WheelEncoderConfig, **kwargs):
        self._wheel_idx = int(wheel_idx)
        super().__init__(
            config=config, sample_period=config.sample_period_s, **kwargs
        )
        self.p.bias_rad_s.set_nominal(float(config.bias_rad_s))
        self.p.scale_error.set_nominal(float(config.scale_error))

    def initialize(self) -> None:
        seed = (
            None
            if self.config.rng_seed is None
            else int(self.config.rng_seed) + self._wheel_idx
        )
        self._rng = np.random.default_rng(seed)

    def update(self, sim_time: float) -> None:
        omega = self.i.omega_true.read().value
        measured = zeros(1) if omega is None else as_tensor(omega).reshape(1)
        measured = measured * (1.0 + float(self.p.scale_error.value))
        measured = measured + float(self.p.bias_rad_s.value)
        if self.config.white_noise_std_rad_s > 0.0:
            measured = measured + as_tensor(
                self._rng.normal(0.0, self.config.white_noise_std_rad_s, size=1)
            )
        if self.config.quantization_rad_s > 0.0:
            quantum = float(self.config.quantization_rad_s)
            measured = torch.round(measured / quantum) * quantum
        self.o.omega_measured.write(measured, sim_time)


@dataclass
class NodeWheelMomentumEstimatorInputs:
    wheel_speed_0: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(1,)
    )
    wheel_speed_1: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(1,)
    )
    wheel_speed_2: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(1,)
    )
    wheel_speed_3: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(1,)
    )


@dataclass
class NodeWheelMomentumEstimatorOutputs:
    h_rw: OutputPort[np.ndarray] = output_port(
        np.ndarray, dtype=float, shape=(3,)
    )


class NodeWheelMomentumEstimator(
    Node[
        NodeWheelMomentumEstimatorInputs,
        NodeWheelMomentumEstimatorOutputs,
        EmptySpec,
        EmptySpec,
    ]
):
    """Reconstruct body-frame wheel momentum from encoder measurements."""

    Inputs = NodeWheelMomentumEstimatorInputs
    Outputs = NodeWheelMomentumEstimatorOutputs

    def __init__(self, wheel_inertia_kgm2: float, **kwargs):
        self._wheel_inertia = float(wheel_inertia_kgm2)
        super().__init__(**kwargs)

    def update(self, sim_time: float) -> None:
        speeds = []
        for index in range(4):
            value = getattr(self.i, f"wheel_speed_{index}").read().value
            speeds.append(0.0 if value is None else as_tensor(value).reshape(-1)[0])
        speed_vector = torch.stack([as_tensor(value) for value in speeds])
        axes = as_tensor(TETRAHEDRAL_WHEEL_AXES, device=speed_vector.device)
        momentum = self._wheel_inertia * torch.sum(
            speed_vector[:, None] * axes, dim=0
        )
        self.o.h_rw.write(momentum, sim_time)
