"""Scheduled wheel, encoder and detector faults with explicit provenance."""

from .catalog import FAULT_PROVENANCE, FaultProvenance, provenance_manifest
from .detector import CameraDarkCurrentFault, CameraPhotosensitivityFault
from .encoder import (
    WheelEncoderBiasFault,
    WheelEncoderBurstBiasFault,
    WheelEncoderIntermittentBiasFault,
)
from .scenarios import (
    FAULT_SCENARIOS,
    FaultScenarioParameters,
    apply_fault_scenario,
    list_fault_scenarios,
)
from .wheel import (
    WheelDwellFrictionFault,
    WheelFrictionOrStallFault,
    WheelIntermittentTorqueFault,
    WheelLossOfEffectivenessFault,
)

__all__ = [
    "CameraDarkCurrentFault",
    "CameraPhotosensitivityFault",
    "FAULT_PROVENANCE",
    "FAULT_SCENARIOS",
    "FaultProvenance",
    "FaultScenarioParameters",
    "WheelDwellFrictionFault",
    "WheelEncoderBiasFault",
    "WheelEncoderBurstBiasFault",
    "WheelEncoderIntermittentBiasFault",
    "WheelFrictionOrStallFault",
    "WheelIntermittentTorqueFault",
    "WheelLossOfEffectivenessFault",
    "apply_fault_scenario",
    "list_fault_scenarios",
    "provenance_manifest",
]
