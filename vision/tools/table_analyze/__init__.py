"""Dining table analysis vision package (PHYZRA-15)."""

from .schema import CameraROIConfig, TableROI, load_roi_config
from .state_machine import TableState, TableStateMachine, FSMConfig

__all__ = [
    "CameraROIConfig",
    "TableROI",
    "load_roi_config",
    "TableState",
    "TableStateMachine",
    "FSMConfig",
]
