"""Bridge artifacts, sparse observations and modal field representation."""

from .datasets import BridgeFieldDataset, ObservationContext
from .domains import TARGET_DOMAINS
from .modal import ModalBasis, fit_modal_basis
from .problem import BridgeTask, ModalBridgeProblem
from .sensors import (
    FPS40_COORDINATES,
    GRID_SIZE,
    NestedSensorView,
    flattened_observation_indices,
    sensor_coordinates,
    sensor_grid_indices,
    sensor_prefix_columns,
    unobserved_grid_mask,
)

__all__ = [
    "FPS40_COORDINATES",
    "GRID_SIZE",
    "TARGET_DOMAINS",
    "BridgeFieldDataset",
    "BridgeTask",
    "ModalBasis",
    "ModalBridgeProblem",
    "NestedSensorView",
    "ObservationContext",
    "fit_modal_basis",
    "flattened_observation_indices",
    "sensor_coordinates",
    "sensor_grid_indices",
    "sensor_prefix_columns",
    "unobserved_grid_mask",
]
