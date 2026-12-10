"""Compact telemetry, plots, and optional visualization collectors."""

from __future__ import annotations

import csv
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from syssim.core import EmptySpec, InputPort, Node, input_port

from ..common import to_bool, to_float, to_numpy
from ..mission.mission_phase import mission_phase_label


def _write_gif_frames(output_path: Path, frames: list[np.ndarray], fps: float) -> None:
    if not frames:
        return
    first = np.asarray(frames[0], dtype=np.uint8)
    height, width = first.shape[:2]
    pix_fmt = "gray" if first.ndim == 2 else "rgb24"
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is not None:
        command = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            pix_fmt,
            "-s:v",
            f"{width}x{height}",
            "-r",
            str(max(float(fps), 1e-6)),
            "-i",
            "pipe:0",
            "-loop",
            "0",
            str(output_path),
        ]
        try:
            with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
                assert process.stdin is not None
                for frame in frames:
                    array = np.asarray(frame, dtype=np.uint8)
                    if pix_fmt == "rgb24" and array.ndim == 2:
                        array = np.repeat(array[..., None], 3, axis=2)
                    if pix_fmt == "rgb24" and array.shape[-1] == 4:
                        array = array[..., :3]
                    if pix_fmt == "gray" and array.ndim == 3:
                        array = array[..., 0]
                    process.stdin.write(np.ascontiguousarray(array).tobytes())
                process.stdin.close()
                if process.wait() == 0:
                    return
        except (OSError, subprocess.SubprocessError, ValueError):
            pass
    imageio.mimsave(output_path, frames, duration=1.0 / max(float(fps), 1e-6), loop=0)


@dataclass
class NodeTrajectoryAnimatorInputs:
    position: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    look_vec: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))


class NodeTrajectoryAnimator(
    Node[NodeTrajectoryAnimatorInputs, EmptySpec, EmptySpec, EmptySpec]
):
    """Collect a decimated 3-D trajectory visualization when explicitly enabled."""

    Inputs = NodeTrajectoryAnimatorInputs

    def __init__(self, output_path: Path, fps: float, enabled: bool = False, **kwargs):
        self._output_path = Path(output_path)
        self._fps = float(fps)
        self._enabled = bool(enabled)
        super().__init__(**kwargs)

    def initialize(self) -> None:
        self._positions: list[np.ndarray] = []
        self._looks: list[np.ndarray] = []

    def update(self, sim_time: float) -> None:
        del sim_time
        position = self.i.position.read().value
        look = self.i.look_vec.read().value
        if self._enabled and position is not None and look is not None:
            self._positions.append(to_numpy(position))
            self._looks.append(to_numpy(look))

    def finalize(self, fault_history=None) -> None:
        del fault_history
        if not self._positions:
            return
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        positions = np.asarray(self._positions)
        looks = np.asarray(self._looks)
        indices = np.linspace(0, len(positions) - 1, min(len(positions), 120)).astype(
            int
        )
        positions, looks = positions[indices], looks[indices]
        limit = max(float(np.max(np.linalg.norm(positions, axis=1))) * 1.05, 1.0)
        frames: list[np.ndarray] = []
        for index in range(len(positions)):
            fig = plt.figure(figsize=(5, 5))
            axis = fig.add_subplot(111, projection="3d")
            axis.plot(*positions[: index + 1].T, color="tab:blue")
            axis.scatter(*positions[index], color="tab:red", s=15)
            scale = 0.08 * limit
            segment = np.vstack(
                (positions[index], positions[index] + scale * looks[index])
            )
            axis.plot(*segment.T, color="tab:green")
            axis.scatter([0], [0], [0], color="tab:brown", s=80)
            axis.set(xlim=(-limit, limit), ylim=(-limit, limit), zlim=(-limit, limit))
            fig.canvas.draw()
            frame = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
            frames.append(frame)
            plt.close(fig)
        _write_gif_frames(self._output_path, frames, self._fps)


@dataclass
class NodeDataRecorderInputs:
    position: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    velocity: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    q: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(4,))
    w: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    q_err: InputPort[np.ndarray] = input_port(np.ndarray, dtype=float, shape=(3,))
    tau_cmd_body: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(3,)
    )
    tau_cmd_wheel: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=float, shape=(4,)
    )
    enabled_wheels: InputPort[np.ndarray] = input_port(
        np.ndarray, dtype=bool, shape=(4,)
    )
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
    wheel_torque_0: InputPort[float] = input_port(float)
    wheel_torque_1: InputPort[float] = input_port(float)
    wheel_torque_2: InputPort[float] = input_port(float)
    wheel_torque_3: InputPort[float] = input_port(float)
    wheel_momentum_fraction_0: InputPort[float] = input_port(float)
    wheel_momentum_fraction_1: InputPort[float] = input_port(float)
    wheel_momentum_fraction_2: InputPort[float] = input_port(float)
    wheel_momentum_fraction_3: InputPort[float] = input_port(float)
    wheel_saturated_0: InputPort[bool] = input_port(bool)
    wheel_saturated_1: InputPort[bool] = input_port(bool)
    wheel_saturated_2: InputPort[bool] = input_port(bool)
    wheel_saturated_3: InputPort[bool] = input_port(bool)
    wheel_current_true_0: InputPort[float] = input_port(float)
    wheel_current_true_1: InputPort[float] = input_port(float)
    wheel_current_true_2: InputPort[float] = input_port(float)
    wheel_current_true_3: InputPort[float] = input_port(float)
    wheel_current_measured_0: InputPort[float] = input_port(float)
    wheel_current_measured_1: InputPort[float] = input_port(float)
    wheel_current_measured_2: InputPort[float] = input_port(float)
    wheel_current_measured_3: InputPort[float] = input_port(float)
    wheel_power_0: InputPort[float] = input_port(float)
    wheel_power_1: InputPort[float] = input_port(float)
    wheel_power_2: InputPort[float] = input_port(float)
    wheel_power_3: InputPort[float] = input_port(float)
    wheel_temperature_true_0: InputPort[float] = input_port(float)
    wheel_temperature_true_1: InputPort[float] = input_port(float)
    wheel_temperature_true_2: InputPort[float] = input_port(float)
    wheel_temperature_true_3: InputPort[float] = input_port(float)
    wheel_temperature_measured_0: InputPort[float] = input_port(float)
    wheel_temperature_measured_1: InputPort[float] = input_port(float)
    wheel_temperature_measured_2: InputPort[float] = input_port(float)
    wheel_temperature_measured_3: InputPort[float] = input_port(float)
    wheel_overtemperature_0: InputPort[bool] = input_port(bool)
    wheel_overtemperature_1: InputPort[bool] = input_port(bool)
    wheel_overtemperature_2: InputPort[bool] = input_port(bool)
    wheel_overtemperature_3: InputPort[bool] = input_port(bool)
    pointing_mode: InputPort[str] = input_port(str)
    fine_acquired: InputPort[bool] = input_port(bool)
    target_error_deg: InputPort[float] = input_port(float)
    fine_noise_deg: InputPort[float] = input_port(float)
    mission_phase_id: InputPort[int] = input_port(int)
    true_anomaly_deg: InputPort[float] = input_port(float)
    science_opportunity_s: InputPort[float] = input_port(float)
    effective_science_s: InputPort[float] = input_port(float)
    accepted_science_s: InputPort[float] = input_port(float)
    science_quality: InputPort[float] = input_port(float)
    science_pointing_error_deg: InputPort[float] = input_port(float)
    science_smear_pixels: InputPort[float] = input_port(float)
    science_payload_enabled: InputPort[bool] = input_port(bool)
    sun_illumination_fraction: InputPort[float] = input_port(float)
    in_eclipse: InputPort[bool] = input_port(bool)
    sun_sensor_valid: InputPort[bool] = input_port(bool)
    active_sun_sensors: InputPort[int] = input_port(int)
    solar_power_w: InputPort[float] = input_port(float)
    load_power_w: InputPort[float] = input_port(float)
    net_power_w: InputPort[float] = input_port(float)
    survival_net_power_w: InputPort[float] = input_port(float)
    stored_energy_wh: InputPort[float] = input_port(float)
    essential_power_lost: InputPort[bool] = input_port(bool)
    essential_power_loss_time_s: InputPort[float] = input_port(float)
    unserved_essential_energy_wh: InputPort[float] = input_port(float)
    state_of_charge: InputPort[float] = input_port(float)
    panel_sun_angle_deg: InputPort[float] = input_port(float)
    thermal_attitude_margin_deg: InputPort[float] = input_port(float)
    thermal_attitude_safe: InputPort[bool] = input_port(bool)
    wheel_thermal_safe: InputPort[bool] = input_port(bool)
    survival_time_margin_s: InputPort[float] = input_port(float)
    survival_ready: InputPort[bool] = input_port(bool)
    bus_voltage_measured_v: InputPort[float] = input_port(float)
    solar_array_current_measured_a: InputPort[float] = input_port(float)
    battery_current_measured_a: InputPort[float] = input_port(float)
    state_of_charge_estimate: InputPort[float] = input_port(float)
    eps_sample_time_s: InputPort[float] = input_port(float)
    eps_valid: InputPort[bool] = input_port(bool)
    sun_safe_error_deg: InputPort[float] = input_port(float)
    sun_safe_acquired: InputPort[bool] = input_port(bool)
    command_mode: InputPort[str] = input_port(str)
    load_shed: InputPort[bool] = input_port(bool)
    nominal_phase_id: InputPort[int] = input_port(int)
    encounter_ready: InputPort[bool] = input_port(bool)


class NodeDataRecorder(Node[NodeDataRecorderInputs, EmptySpec, EmptySpec, EmptySpec]):
    """Record physical state, sensor measurements and nominal commands for audit."""

    Inputs = NodeDataRecorderInputs

    def __init__(
        self,
        output_prefix: Path,
        enabled: bool = True,
        soc_redline: float = 0.2,
        wheel_temperature_redline_c: float = 70.0,
        **kwargs,
    ):
        self._output_prefix = Path(output_prefix)
        self._enabled = bool(enabled)
        self._soc_redline = float(soc_redline)
        self._wheel_temperature_redline_c = float(wheel_temperature_redline_c)
        super().__init__(**kwargs)
        self._ports = tuple(
            (name, getattr(self.i, name)) for name in self.i.__dataclass_fields__
        )

    def initialize(self) -> None:
        self._rows: list[dict[str, Any]] = []

    def update(self, sim_time: float) -> None:
        if not self._enabled:
            return
        values = {name: port.read().value for name, port in self._ports}
        if any(value is None for value in values.values()):
            return
        position = to_numpy(values["position"])
        velocity = to_numpy(values["velocity"])
        q = to_numpy(values["q"])
        w = to_numpy(values["w"])
        q_err = to_numpy(values["q_err"])
        body_command = to_numpy(values["tau_cmd_body"])
        wheel_command = to_numpy(values["tau_cmd_wheel"])
        enabled_wheels = to_numpy(values["enabled_wheels"])
        speeds = [to_numpy(values[f"wheel_speed_{index}"])[0] for index in range(4)]
        torques = [to_float(values[f"wheel_torque_{index}"]) for index in range(4)]
        row: dict[str, Any] = {
            "t": float(sim_time),
            **{f"r{axis}": float(position[i]) for i, axis in enumerate("xyz")},
            **{f"v{axis}": float(velocity[i]) for i, axis in enumerate("xyz")},
            **{name: float(q[i]) for i, name in enumerate(("qw", "qx", "qy", "qz"))},
            **{f"w{axis}": float(w[i]) for i, axis in enumerate("xyz")},
            **{f"qerr{axis}": float(q_err[i]) for i, axis in enumerate("xyz")},
            **{
                f"tau_cmd_{axis}": float(body_command[i])
                for i, axis in enumerate("xyz")
            },
            **{f"wheel_cmd_{i}": float(wheel_command[i]) for i in range(4)},
            **{f"wheel_enabled_{i}": float(bool(enabled_wheels[i])) for i in range(4)},
            **{f"ws{i}": float(speeds[i]) for i in range(4)},
            **{f"wt{i}": float(torques[i]) for i in range(4)},
            **{
                f"wheel_current_true_{i}": to_float(values[f"wheel_current_true_{i}"])
                for i in range(4)
            },
            **{
                f"wheel_current_measured_{i}": to_float(
                    values[f"wheel_current_measured_{i}"]
                )
                for i in range(4)
            },
            **{
                f"wheel_power_{i}": to_float(values[f"wheel_power_{i}"])
                for i in range(4)
            },
            **{
                f"wheel_temperature_true_{i}": to_float(
                    values[f"wheel_temperature_true_{i}"]
                )
                for i in range(4)
            },
            **{
                f"wheel_temperature_measured_{i}": to_float(
                    values[f"wheel_temperature_measured_{i}"]
                )
                for i in range(4)
            },
            **{
                f"wheel_overtemperature_{i}": float(
                    to_bool(values[f"wheel_overtemperature_{i}"])
                )
                for i in range(4)
            },
            **{
                f"wheel_momentum_fraction_{i}": to_float(
                    values[f"wheel_momentum_fraction_{i}"]
                )
                for i in range(4)
            },
            **{
                f"wheel_saturated_{i}": float(to_bool(values[f"wheel_saturated_{i}"]))
                for i in range(4)
            },
            "pointing_mode": str(values["pointing_mode"]),
            "fine_acquired": float(to_bool(values["fine_acquired"])),
            "target_error_deg": to_float(values["target_error_deg"]),
            "fine_noise_deg": to_float(values["fine_noise_deg"]),
            "mission_phase_id": int(to_float(values["mission_phase_id"])),
            "mission_phase": mission_phase_label(
                int(to_float(values["mission_phase_id"]))
            ),
            "true_anomaly_deg": to_float(values["true_anomaly_deg"]),
            "science_opportunity_s": to_float(values["science_opportunity_s"]),
            "effective_science_s": to_float(values["effective_science_s"]),
            "accepted_science_s": to_float(values["accepted_science_s"]),
            "science_quality": to_float(values["science_quality"]),
            "science_pointing_error_deg": to_float(
                values["science_pointing_error_deg"]
            ),
            "science_smear_pixels": to_float(values["science_smear_pixels"]),
            "science_payload_enabled": float(
                to_bool(values["science_payload_enabled"])
            ),
            "sun_illumination_fraction": to_float(values["sun_illumination_fraction"]),
            "in_eclipse": float(to_bool(values["in_eclipse"])),
            "sun_sensor_valid": float(to_bool(values["sun_sensor_valid"])),
            "active_sun_sensors": int(to_float(values["active_sun_sensors"])),
            "solar_power_w": to_float(values["solar_power_w"]),
            "load_power_w": to_float(values["load_power_w"]),
            "net_power_w": to_float(values["net_power_w"]),
            "survival_net_power_w": to_float(values["survival_net_power_w"]),
            "stored_energy_wh": to_float(values["stored_energy_wh"]),
            "essential_power_lost": float(to_bool(values["essential_power_lost"])),
            "essential_power_loss_time_s": to_float(values["essential_power_loss_time_s"]),
            "unserved_essential_energy_wh": to_float(values["unserved_essential_energy_wh"]),
            "state_of_charge": to_float(values["state_of_charge"]),
            "panel_sun_angle_deg": to_float(values["panel_sun_angle_deg"]),
            "thermal_attitude_margin_deg": to_float(
                values["thermal_attitude_margin_deg"]
            ),
            "thermal_attitude_safe": float(to_bool(values["thermal_attitude_safe"])),
            "wheel_thermal_safe": float(to_bool(values["wheel_thermal_safe"])),
            "survival_time_margin_s": to_float(values["survival_time_margin_s"]),
            "survival_ready": float(to_bool(values["survival_ready"])),
            "bus_voltage_measured_v": to_float(values["bus_voltage_measured_v"]),
            "solar_array_current_measured_a": to_float(
                values["solar_array_current_measured_a"]
            ),
            "battery_current_measured_a": to_float(
                values["battery_current_measured_a"]
            ),
            "state_of_charge_estimate": to_float(values["state_of_charge_estimate"]),
            "eps_sample_time_s": to_float(values["eps_sample_time_s"]),
            "eps_valid": float(to_bool(values["eps_valid"])),
            "sun_safe_error_deg": to_float(values["sun_safe_error_deg"]),
            "sun_safe_acquired": float(to_bool(values["sun_safe_acquired"])),
            "command_mode": str(values["command_mode"]),
            "load_shed": float(to_bool(values["load_shed"])),
            "nominal_phase_id": int(to_float(values["nominal_phase_id"])),
            "encounter_ready": float(to_bool(values["encounter_ready"])),
        }
        self._rows.append(row)

    def finalize(self, fault_history=None) -> None:
        del fault_history
        if not self._enabled or not self._rows:
            return
        self._output_prefix.parent.mkdir(parents=True, exist_ok=True)
        keys = list(self._rows[0])
        with self._output_prefix.with_suffix(".csv").open(
            "w", newline="", encoding="utf-8"
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=keys)
            writer.writeheader()
            writer.writerows(self._rows)
        string_keys = {
            "pointing_mode",
            "mission_phase",
            "command_mode",
        }
        arrays = {
            key: np.asarray(
                [row[key] for row in self._rows],
                dtype=str if key in string_keys else float,
            )
            for key in keys
        }
        np.savez(self._output_prefix.with_suffix(".npz"), **arrays)
        self._save_plots(arrays)

    def _save_plots(self, values: dict[str, np.ndarray]) -> None:
        time_h = values["t"] / 3600.0
        output_dir = self._output_prefix.parent

        fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        axes[0].semilogy(time_h, np.maximum(values["target_error_deg"], 1e-5))
        axes[0].set_ylabel("Target error [deg]")
        axes[0].grid(True, alpha=0.3)
        axes[1].step(
            time_h, values["fine_acquired"], where="post", label="fine acquired"
        )
        axes[1].set_ylabel("State")
        axes[1].legend()
        axes[1].grid(True, alpha=0.3)
        axes[2].plot(time_h, values["science_quality"], label="usable science")
        axes[2].set(xlabel="Time [h]", ylabel="Science score")
        axes[2].set_ylim(-0.05, 1.05)
        axes[2].grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / "pointing.png", dpi=150)
        plt.close(fig)

        fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)
        axes[0].step(time_h, values["nominal_phase_id"], where="post", label="onboard phase")
        axes[0].step(time_h, values["mission_phase_id"], where="post", linestyle="--", label="truth phase")
        axes[0].set_yticks(range(5), ["Approach", "Pre-encounter", "Science", "Post-encounter", "Cruise"])
        axes[0].legend()
        axes[1].step(time_h, values["encounter_ready"], where="post", label="ready")
        axes[1].step(time_h, values["science_payload_enabled"], where="post", label="payload")
        axes[1].set_ylabel("Command / readiness")
        axes[1].legend()
        axes[2].plot(time_h, values["state_of_charge"], label="battery SOC")
        axes[2].set(xlabel="Time [h]", ylabel="SOC")
        for axis in axes:
            axis.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / "sequence.png", dpi=150)
        plt.close(fig)

        fig, axes = plt.subplots(4, 1, figsize=(9, 10), sharex=True)
        axes[0].plot(time_h, values["state_of_charge"], label="SOC")
        axes[0].axhline(
            self._soc_redline,
            color="tab:red",
            linestyle="--",
            label="SOC redline",
        )
        axes[0].legend()
        axes[0].set_ylabel("SOC")
        axes[1].plot(time_h, values["solar_power_w"], label="solar")
        axes[1].plot(time_h, values["load_power_w"], label="load")
        axes[1].plot(time_h, values["net_power_w"], label="net")
        axes[1].legend()
        axes[1].set_ylabel("Power [W]")
        axes[2].plot(time_h, values["panel_sun_angle_deg"], label="panel-Sun angle")
        axes[2].plot(time_h, values["sun_safe_error_deg"], label="safe-point error")
        axes[2].set(xlabel="Time [h]", ylabel="Angle [deg]")
        axes[2].legend()
        for index in range(4):
            axes[3].plot(
                time_h,
                values[f"wheel_temperature_true_{index}"],
                label=f"wheel {index}",
            )
        axes[3].axhline(
            self._wheel_temperature_redline_c,
            color="tab:red",
            linestyle="--",
            label="redline",
        )
        axes[3].set(xlabel="Time [h]", ylabel="Wheel temp [C]")
        axes[3].legend(ncol=3)
        for axis in axes:
            axis.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / "health.png", dpi=150)
        plt.close(fig)

        fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
        for index in range(4):
            axes[0].plot(time_h, values[f"ws{index}"], label=f"wheel {index}")
            axes[1].plot(time_h, values[f"wt{index}"], label=f"wheel {index}")
            axes[0].plot(
                time_h[values[f"wheel_saturated_{index}"] >= 0.5],
                values[f"ws{index}"][values[f"wheel_saturated_{index}"] >= 0.5],
                linestyle="none",
                marker="x",
            )
        axes[0].set_ylabel("Encoder speed [rad/s]")
        axes[1].set(xlabel="Time [h]", ylabel="Physical torque [Nm]")
        axes[0].legend(ncol=2)
        for axis in axes:
            axis.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / "wheels.png", dpi=150)
        plt.close(fig)


@dataclass
class NodeFrameCollectorInputs:
    image: InputPort[np.ndarray] = input_port(np.ndarray)
    mask: InputPort[np.ndarray] = input_port(np.ndarray)


class NodeFrameCollector(
    Node[NodeFrameCollectorInputs, EmptySpec, EmptySpec, EmptySpec]
):
    """Collect optional renderer outputs for visualization only."""

    Inputs = NodeFrameCollectorInputs

    def __init__(
        self,
        output_path: Path,
        output_mask_path: Path | None = None,
        fps: float = 20.0,
        **kwargs,
    ):
        self._output_path = Path(output_path)
        self._output_mask_path = (
            None if output_mask_path is None else Path(output_mask_path)
        )
        self._fps = float(fps)
        super().__init__(**kwargs)

    def initialize(self) -> None:
        self._image_frames: list[np.ndarray] = []
        self._mask_frames: list[np.ndarray] = []

    def update(self, sim_time: float) -> None:
        del sim_time
        image = self.i.image.read().value
        mask = self.i.mask.read().value
        if image is not None:
            self._image_frames.append(np.asarray(image, dtype=np.uint8))
        if mask is not None:
            self._mask_frames.append(np.asarray(mask, dtype=np.uint8))

    def finalize(self, fault_history=None) -> None:
        del fault_history
        if self._image_frames:
            self._output_path.parent.mkdir(parents=True, exist_ok=True)
            _write_gif_frames(self._output_path, self._image_frames, self._fps)
        if self._mask_frames and self._output_mask_path is not None:
            self._output_mask_path.parent.mkdir(parents=True, exist_ok=True)
            _write_gif_frames(self._output_mask_path, self._mask_frames, self._fps)
