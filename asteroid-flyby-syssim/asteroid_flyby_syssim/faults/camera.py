"""Detector readout faults on measured frames, not display-only images.

Region faults use syssim's existing transforms in normalized full-well units.
The synthetic bearing-bias fault remains an explicit software ablation.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from syssim.core import NodeSystem
from syssim.fault import (
    DeadRegionImageFault,
    FaultMetadata,
    FaultSchedule,
    IntermittentDropoutFault,
    IntermittentSchedule,
    TransformFault,
    resolve_fault_targets,
)


class _MeasuredFrameFault:
    """Adapt existing array transforms to immutable electron-valued packets."""

    def transform(self, value, *, context, target):
        """Corrupt the measured image while retaining acquisition metadata."""
        if value is None:
            return None
        full_well = target.node.config.full_well_e
        pixels = super().transform(value.image_e/full_well, context=context, target=target)*full_well
        pixels.setflags(write=False)
        return replace(value, image_e=pixels)


class CameraHotPixelsFault(_MeasuredFrameFault, DeadRegionImageFault):
    """Saturated hot-pixel region in rendered camera output."""

    def __init__(
        self,
        system: NodeSystem,
        *,
        camera_name: str = "optical_camera",
        start_time_s: float = 1.0,
        duration_s: float = float("inf"),
        rectangle: tuple[int, int, int, int] = (0, 8, 0, 8),
    ):
        """Configure CameraHotPixelsFault on the measured camera boundary."""
        super().__init__(
            name="camera_hot_pixels",
            rectangle=rectangle,
            mode="hot",
            schedule=FaultSchedule(start_time_s=start_time_s, duration_s=duration_s),
            targets=resolve_fault_targets(system, [f"{camera_name}.frame"]),
            metadata=FaultMetadata(
                family="camera_hot_pixels",
                source_keys=("gallon_camera_faults_2026",),
                parameters={"rectangle": rectangle},
            ),
        )


class CameraSaturationFault(_MeasuredFrameFault, DeadRegionImageFault):
    """Full-frame saturation used as a bounded stray-light approximation."""

    def __init__(
        self,
        system: NodeSystem,
        *,
        camera_name: str = "optical_camera",
        start_time_s: float = 1.0,
        duration_s: float = float("inf"),
    ):
        """Configure CameraSaturationFault on the measured camera boundary."""
        super().__init__(
            name="camera_saturation",
            rectangle=(0, 1_000_000, 0, 1_000_000),
            mode="saturated",
            schedule=FaultSchedule(start_time_s=start_time_s, duration_s=duration_s),
            targets=resolve_fault_targets(system, [f"{camera_name}.frame"]),
            metadata=FaultMetadata(
                family="camera_saturation_or_stray_light",
                source_keys=("gallon_camera_faults_2026",),
                parameters={},
            ),
        )


class CameraDeadRegionFault(_MeasuredFrameFault, DeadRegionImageFault):
    """Dead detector region affecting the rendered camera image."""

    def __init__(
        self,
        system: NodeSystem,
        *,
        camera_name: str = "optical_camera",
        start_time_s: float = 1.0,
        duration_s: float = float("inf"),
        rectangle: tuple[int, int, int, int] = (0, 16, 0, 16),
    ):
        """Configure CameraDeadRegionFault on the measured camera boundary."""
        super().__init__(
            name="camera_dead_region",
            rectangle=rectangle,
            mode="dead",
            schedule=FaultSchedule(start_time_s=start_time_s, duration_s=duration_s),
            targets=resolve_fault_targets(system, [f"{camera_name}.frame"]),
            metadata=FaultMetadata(
                family="camera_dead_region",
                description="Detector-region failure affecting image pixels; the synthetic mask remains evaluation truth.",
                source_keys=("gallon_camera_faults_2026",),
                parameters={"rectangle": rectangle},
            ),
        )


class CameraIntermittentReadoutGapFault(_MeasuredFrameFault, IntermittentDropoutFault):
    """Intermittent zeroed camera readout windows."""

    def __init__(
        self,
        system: NodeSystem,
        *,
        camera_name: str = "optical_camera",
        start_time_s: float = 1.0,
        duration_s: float = float("inf"),
        period_s: float = 1.0,
        duty_cycle: float = 0.5,
    ):
        """Configure CameraIntermittentReadoutGapFault on the measured camera boundary."""
        super().__init__(
            name="camera_intermittent_readout_gap",
            mode="zero",
            schedule=IntermittentSchedule(
                start_time_s=start_time_s,
                duration_s=duration_s,
                period_s=period_s,
                duty_cycle=duty_cycle,
            ),
            targets=resolve_fault_targets(system, [f"{camera_name}.frame"]),
            metadata=FaultMetadata(
                family="camera_intermittent_readout_gap",
                source_keys=("gallon_camera_faults_2026",),
                parameters={"period_s": period_s, "duty_cycle": duty_cycle},
            ),
        )


class CameraDeadLinesFault(_MeasuredFrameFault, DeadRegionImageFault):
    """Representative failed readout columns."""

    def __init__(
        self,
        system: NodeSystem,
        *,
        camera_name: str = "optical_camera",
        start_time_s: float,
        columns=(96, 192, 320, 416),
        duration_s: float = float("inf"),
    ):
        """Configure CameraDeadLinesFault on the measured camera boundary."""
        super().__init__(
            name="camera_dead_lines",
            columns=tuple(columns),
            mode="dead",
            schedule=FaultSchedule(start_time_s=start_time_s, duration_s=duration_s),
            targets=resolve_fault_targets(system, [f"{camera_name}.frame"]),
            metadata=FaultMetadata(
                family="camera_dead_lines",
                source_keys=("gallon_camera_faults_2026",),
                parameters={"columns": tuple(columns)},
            ),
        )


class CameraScatteredDefectsFault(TransformFault):
    """Deterministic scattered clusters without runtime defect-map telemetry."""

    def __init__(
        self,
        system: NodeSystem,
        *,
        camera_name: str = "optical_camera",
        start_time_s: float,
        seed: int = 4242,
        density: float = 0.02,
        duration_s: float = float("inf"),
    ):
        """Configure CameraScatteredDefectsFault on the measured camera boundary."""
        self._full_well_e = system.get_node(camera_name).config.full_well_e
        self._seed = int(seed)
        self._density = float(np.clip(density, 0.0, 1.0))
        super().__init__(
            name="camera_scattered_defects",
            schedule=FaultSchedule(start_time_s=start_time_s, duration_s=duration_s),
            targets=resolve_fault_targets(system, [f"{camera_name}.frame"]),
            metadata=FaultMetadata(
                family="camera_scattered_defects",
                source_keys=("gallon_camera_faults_2026",),
                parameters={"seed": seed, "density": self._density},
            ),
        )

    def transform(self, value, *, context, target):
        """Apply deterministic detector clusters to an immutable measured frame."""
        del target
        if value is None:
            return None
        image = value.image_e.copy()
        rng = np.random.default_rng(self._seed)
        cluster_count = max(
            1, round(self._density * image.shape[0] * image.shape[1] / 25.0)
        )
        for _ in range(cluster_count):
            row, col = rng.integers(image.shape[0]), rng.integers(image.shape[1])
            radius = int(rng.integers(1, 5))
            image[
                max(0, row - radius) : row + radius + 1,
                max(0, col - radius) : col + radius + 1,
            ] = rng.choice((0, self._full_well_e))
        image.setflags(write=False)
        return replace(value, image_e=image)


class OpticalNavigationBiasFault(TransformFault):
    """Software-output bias used to separate model inconsistency from pixels."""

    def __init__(
        self,
        system: NodeSystem,
        *,
        camera_name: str = "optical_camera",
        start_time_s: float,
        bias=(0.4, -0.2),
        duration_s: float = float("inf"),
    ):
        """Configure OpticalNavigationBiasFault on the measured camera boundary."""
        self._bias = np.asarray(bias, dtype=float)
        self._calibration = system.get_node(camera_name).config.calibration()
        super().__init__(
            name="optical_navigation_bias",
            schedule=FaultSchedule(start_time_s=start_time_s, duration_s=duration_s),
            targets=resolve_fault_targets(system, ["opnav.estimate"]),
            metadata=FaultMetadata(
                family="optical_navigation_output_bias",
                description=(
                    "Synthetic interface-corruption ablation; not a "
                    "literature-derived occurrence model."
                ),
                parameters={"bias": tuple(bias)},
            ),
        )

    def transform(self, value, *, context, target):
        """Apply an explicit angular output bias, leaving image pixels unchanged."""
        from scipy.spatial.transform import Rotation
        if value is None:
            return None
        cx, cy = np.asarray(value.centroid_pixels) + self._bias
        delta = [0., self._bias[1]/self._calibration.fy, self._bias[0]/self._calibration.fx]
        bearing = Rotation.from_rotvec(delta).apply(value.bearing_i)
        return replace(value, centroid_pixels=(float(cx), float(cy)), bearing_i=tuple(bearing))
