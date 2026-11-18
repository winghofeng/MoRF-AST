"""Sparse sensor layouts and nested sensor-count views."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch

GRID_SIZE = 128


def _farthest_point_order(
    candidates: np.ndarray, start_xy: tuple[float, float]
) -> list[int]:
    distance_to_start = np.linalg.norm(
        candidates - np.asarray(start_xy, np.float64)[None], axis=1
    )
    order = [int(np.argmin(distance_to_start))]
    nearest = np.linalg.norm(candidates - candidates[order[0]][None], axis=1)
    nearest[order[0]] = -1.0
    while len(order) < len(candidates):
        next_index = int(np.argmax(nearest))
        order.append(next_index)
        nearest = np.minimum(
            nearest,
            np.linalg.norm(candidates - candidates[next_index][None], axis=1),
        )
        nearest[order] = -1.0
    return order


def _farthest_point_deck_layout(count: int) -> np.ndarray:
    x_coordinates = np.linspace(4.0, 28.0, 8)
    y_coordinates = np.linspace(2.0, 14.0, 6)
    candidates = np.array(
        [(x, y) for x in x_coordinates for y in y_coordinates], np.float64
    )
    order = _farthest_point_order(candidates, (16.0, 8.0))
    return candidates[order[:count]].copy()


FPS40_COORDINATES = _farthest_point_deck_layout(40)


def sensor_coordinates(layout: str = "fps40", count: int | None = None) -> np.ndarray:
    """Return physical ``(x, y)`` locations in the deterministic layout order."""

    if layout != "fps40":
        raise ValueError(f"Unsupported sensor layout {layout!r}")
    selected = len(FPS40_COORDINATES) if count is None else int(count)
    if not 0 < selected <= len(FPS40_COORDINATES):
        raise ValueError(
            f"sensor count must be in [1, {len(FPS40_COORDINATES)}], got {selected}"
        )
    return FPS40_COORDINATES[:selected].copy()


def sensor_grid_indices(
    x_coordinates: torch.Tensor,
    y_coordinates: torch.Tensor,
    layout: str = "fps40",
    count: int | None = None,
) -> torch.Tensor:
    """Map physical sensor locations to nearest ``(row, column)`` grid indices."""

    if x_coordinates.ndim != 1 or y_coordinates.ndim != 1:
        raise ValueError("grid coordinates must be one-dimensional")
    indices = []
    for x_value, y_value in sensor_coordinates(layout, count):
        row = int(torch.argmin(torch.abs(x_coordinates - x_value)))
        column = int(torch.argmin(torch.abs(y_coordinates - y_value)))
        indices.append((row, column))
    return torch.tensor(indices, dtype=torch.long)


def flattened_observation_indices(
    sensor_indices: torch.Tensor,
    channels: Sequence[int],
    *,
    grid_size: int = GRID_SIZE,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Build channel-major indices into flattened ``[channel, x, y]`` fields."""

    if sensor_indices.ndim != 2 or sensor_indices.shape[1] != 2:
        raise ValueError("sensor_indices must have shape [n_sensors, 2]")
    rows = sensor_indices[:, 0].to(device=device)
    columns = sensor_indices[:, 1].to(device=device)
    pixels_per_channel = grid_size * grid_size
    return torch.cat(
        [
            int(channel) * pixels_per_channel + rows * grid_size + columns
            for channel in channels
        ]
    ).to(dtype=torch.long)


def unobserved_grid_mask(
    sensor_indices: torch.Tensor,
    *,
    grid_size: int = GRID_SIZE,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Return the spatial scoring mask, excluding sensor locations."""

    mask = torch.ones(grid_size, grid_size, dtype=torch.bool, device=device)
    locations = sensor_indices.to(device=device)
    mask[locations[:, 0], locations[:, 1]] = False
    return mask


def sensor_prefix_columns(
    active_count: int,
    master_count: int,
    channel_count: int,
    *,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Select a nested spatial prefix from channel-major observations."""

    active_count = int(active_count)
    master_count = int(master_count)
    channel_count = int(channel_count)
    if not 0 < active_count <= master_count:
        raise ValueError(
            f"active_count must be in [1, {master_count}], got {active_count}"
        )
    if channel_count <= 0:
        raise ValueError("channel_count must be positive")
    return torch.cat(
        [
            torch.arange(
                block * master_count,
                block * master_count + active_count,
                dtype=torch.long,
                device=device,
            )
            for block in range(channel_count)
        ]
    )


@dataclass(frozen=True)
class NestedSensorView:
    """Indices needed to compare nested prefixes of one master sensor layout."""

    master_count: int
    active_count: int
    channel_count: int
    columns: torch.Tensor
    master_sensor_indices: torch.Tensor
    active_sensor_indices: torch.Tensor
    master_observation_indices: torch.Tensor
    common_scoring_mask: torch.Tensor

    @property
    def master_observation_count(self) -> int:
        return self.master_count * self.channel_count

    @property
    def active_observation_count(self) -> int:
        return self.active_count * self.channel_count

    def select(self, observations: torch.Tensor) -> torch.Tensor:
        """Select the active prefix while preserving channel-major order."""

        if observations.ndim != 2:
            raise ValueError("observations must have shape [n_events, n_observations]")
        if observations.shape[1] != self.master_observation_count:
            raise ValueError(
                "expected "
                f"{self.master_observation_count} master observations, got "
                f"{observations.shape[1]}"
            )
        return observations[:, self.columns.to(observations.device)]


__all__ = [
    "GRID_SIZE",
    "FPS40_COORDINATES",
    "NestedSensorView",
    "flattened_observation_indices",
    "sensor_coordinates",
    "sensor_grid_indices",
    "sensor_prefix_columns",
    "unobserved_grid_mask",
]
