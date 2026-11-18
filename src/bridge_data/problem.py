"""Case 1 POD coordinates, sparse measurements and nested FPS40 layouts."""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch

from bridge_sim.grid import GridSpec, default_bridge, grid_coords
from bridge_sim.solver import FIELD_NAMES

from .datasets import (
    FIELD_SHAPE,
    BridgeFieldDataset,
    ObservationContext,
    target_directory,
)
from .domains import TARGET_DOMAINS, context_seed
from .modal import ModalBasis
from .sensors import (
    GRID_SIZE,
    NestedSensorView,
    flattened_observation_indices,
    sensor_grid_indices,
    sensor_prefix_columns,
    unobserved_grid_mask,
)


@dataclass(frozen=True)
class BridgeTask:
    modal_dimension: int = 192
    sensor_count: int = 40
    evaluation_seed: int = 7
    observed_channels: ClassVar = (0, 1, 2, 3)
    target_domains: ClassVar = TARGET_DOMAINS
    sensor_layout: ClassVar = "fps40"
    observation_noise_std: ClassVar = 0.05


class ModalBridgeProblem:
    """Load a Case 1 source representation and its fixed physical measurement system."""

    field_shape = FIELD_SHAPE
    field_names = FIELD_NAMES

    def __init__(
        self,
        data_root,
        *,
        dimension=192,
        count=8000,
        device="cpu",
        evaluation_seed=7,
        source=None,
    ):
        self.data_root = Path(data_root)
        self.device = torch.device(device)
        self.task = BridgeTask(
            modal_dimension=dimension, evaluation_seed=evaluation_seed
        )
        if source is None:
            source = torch.load(
                self.data_root / "source.pt", map_location="cpu", weights_only=True
            )
        payload = source
        if count != len(source["training_coefficients"]):
            if count not in source["subsets"]:
                raise ValueError(f"source.pt has no representation for N={count}")
            payload = source["subsets"][count]
        basis = ModalBasis.from_checkpoint(payload)
        if not 1 <= dimension <= basis.dimension:
            raise ValueError(f"N={count} supports 1 to {basis.dimension} POD modes")
        self.source_basis = ModalBasis(
            basis.mean,
            basis.modes[:, :dimension],
            basis.variances[:dimension],
            basis.cumulative_energy[:dimension],
        ).to(self.device)
        self.channel_scales = np.asarray(payload["field_scales"], dtype=np.float64)
        self.sensor_scales = np.asarray(source["sensor_scales"], dtype=np.float64)
        full_source_scales = np.asarray(source["field_scales"], dtype=np.float64)
        for scales in (self.channel_scales, self.sensor_scales, full_source_scales):
            if scales.shape != (7,) or not np.all(np.isfinite(scales) & (scales > 0)):
                raise ValueError("Case 1 requires seven finite, positive channel scales")
        self._query_field_scales = full_source_scales[:4]
        self.channel_scales_tensor = torch.as_tensor(
            self.channel_scales, device=self.device
        )
        x, y = grid_coords(
            default_bridge(),
            GridSpec(nx=GRID_SIZE, ny=GRID_SIZE),
            device="cpu",
            dtype=torch.float64,
        )
        self.sensor_indices = sensor_grid_indices(x, y, self.task.sensor_layout, 40)
        self._master_sensor_indices = self.sensor_indices
        self.observation_indices = flattened_observation_indices(
            self.sensor_indices, self.task.observed_channels, device=self.device
        )
        self.scoring_mask = unobserved_grid_mask(
            self.sensor_indices, device=self.device
        )
        self.observation_ratio = torch.as_tensor(
            np.repeat(self.channel_scales[:4] / self.sensor_scales[:4], 40),
            device=self.device,
        )
        self._columns = None
        self.training_coefficients = payload["training_coefficients"][:, :dimension].to(
            self.device
        )
        self.validation_coefficients = payload["validation_coefficients"][
            :, :dimension
        ].to(self.device)
        self.training_observations = payload["training_observations"].to(self.device)
        self.validation_observations = payload["validation_observations"].to(
            self.device
        )
        self.training_ids = np.asarray(payload["training_ids"])
        self.validation_ids = np.asarray(payload["validation_ids"])
        if len(self.training_coefficients) != count:
            raise ValueError(
                f"Source representation has the wrong training size for N={count}"
            )

    @property
    def modal_dimension(self) -> int:
        """Number of normalized POD coefficients retained by the source basis."""

        return self.source_basis.dimension

    @property
    def retained_energy(self) -> float:
        """Fraction of source-field variance captured by the retained POD modes."""

        return self.source_basis.retained_energy

    @property
    def observation_count(self) -> int:
        """Number of scalar sensor values in one flattened observation vector."""

        return int(self.observation_indices.numel())

    @property
    def sensor_count(self) -> int:
        """Number of active spatial sensor locations in this problem view."""

        return int(self.sensor_indices.shape[0])

    def standardize(self, fields: np.ndarray | torch.Tensor):
        """Scale physical response channels by the source field scales used for POD.

        Inputs may have arbitrary leading dimensions but must end in
        ``(7, 128, 128)``. The output has the same shape.
        """

        if tuple(fields.shape[-3:]) != FIELD_SHAPE:
            raise ValueError(
                f"fields must end with {FIELD_SHAPE}, got {tuple(fields.shape)}"
            )
        leading = (1,) * (fields.ndim - 3)
        scale_shape = (*leading, len(FIELD_NAMES), 1, 1)
        if torch.is_tensor(fields):
            scales = self.channel_scales_tensor.to(
                device=fields.device, dtype=fields.dtype
            ).reshape(scale_shape)
            return fields / scales
        return fields / self.channel_scales.reshape(scale_shape)

    def to_physical(self, standardized_fields: torch.Tensor) -> torch.Tensor:
        """Restore native channel units while preserving leading dimensions.

        The input must end in ``(7, 128, 128)`` and is multiplied by the same
        source field scales used by :meth:`standardize`.
        """

        if tuple(standardized_fields.shape[-3:]) != FIELD_SHAPE:
            raise ValueError(
                f"fields must end with {FIELD_SHAPE}, got {standardized_fields.shape}"
            )
        leading = (1,) * (standardized_fields.ndim - 3)
        scales = self.channel_scales_tensor.to(
            device=standardized_fields.device,
            dtype=standardized_fields.dtype,
        ).reshape(*leading, len(FIELD_NAMES), 1, 1)
        return standardized_fields * scales

    def flatten_fields(self, fields: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Standardize and flatten a batch of physical response fields.

        ``fields`` must have shape ``(events, 7, 128, 128)`` in native physical
        channel units. The result is a float64 tensor on ``self.device`` with
        shape ``(events, 7 * 128 * 128)``; channel-major spatial ordering is
        the same ordering used by the POD basis and observation indices.
        """

        standardized = self.standardize(fields)
        return torch.as_tensor(
            standardized.reshape(len(fields), -1),
            dtype=torch.float64,
            device=self.device,
        )

    def encode(self, fields: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Encode physical fields as unit-variance source POD coefficients.

        A batch ``(events, 7, 128, 128)`` is source-standardized, flattened,
        projected onto the retained POD modes, and divided by each modal
        standard deviation. The result has shape ``(events, n_modes)``.
        """

        return self.source_basis.encode(self.flatten_fields(fields))

    def decode(
        self, coefficients: torch.Tensor, *, physical_units: bool = True
    ) -> torch.Tensor:
        """Decode coefficients to ``[..., 7, 128, 128]`` response fields.

        Coefficients must end in ``n_modes`` and may carry arbitrary leading
        dimensions such as event and posterior-sample axes. By default fields
        are returned in native response units; ``physical_units=False`` keeps
        source-standardized channel units.
        """

        standardized = self.source_basis.decode(coefficients, field_shape=FIELD_SHAPE)
        return self.to_physical(standardized) if physical_units else standardized

    def observation_operator(
        self,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Return ``(G, y0, noise_std)`` for the modal observation model.

        Standardized observations obey ``y = y0 + G c + error``, where ``c``
        contains unit-variance source POD coefficients.  The returned operator
        is float64 and has shape ``[n_observations, n_modes]``.
        """

        standard_deviations = self.source_basis.variances.sqrt()
        operator = (
            self.source_basis.modes[self.observation_indices]
            * standard_deviations[None, :]
        ).to(dtype=torch.float64)
        offset = (
            self.source_basis.mean[self.observation_indices]
            .to(dtype=torch.float64)
            .clone()
        )
        return (
            operator * self.observation_ratio[:, None],
            offset * self.observation_ratio,
            self.task.observation_noise_std,
        )

    @torch.no_grad()
    def truncation_covariance(self) -> torch.Tensor:
        r"""Estimate the covariance of observation residuals omitted by the POD basis.

        For source training and validation events, form ``r = y - y0 - G c``,
        center the residuals, and compute ``r.T @ r / n``. The result has shape
        ``(n_observations, n_observations)``.
        """

        operator, offset, _ = self.observation_operator()
        observations = torch.cat(
            [self.training_observations, self.validation_observations], dim=0
        ).to(device=operator.device, dtype=torch.float64)
        coefficients = torch.cat(
            [self.training_coefficients, self.validation_coefficients], dim=0
        ).to(device=operator.device, dtype=torch.float64)
        residual = observations - (offset[None] + coefficients @ operator.T)
        centered = residual - residual.mean(dim=0, keepdim=True)
        return centered.T @ centered / len(centered)

    def master_clean_observations(
        self, fields: np.ndarray | torch.Tensor
    ) -> torch.Tensor:
        """Measure physical fields at FPS40 in the sensor units shared by all source fits."""
        if fields.ndim != 4 or tuple(fields.shape[1:]) != FIELD_SHAPE:
            raise ValueError(
                f"Expected physical fields with shape (events, {FIELD_SHAPE})"
            )
        rows, cols = self._master_sensor_indices.T
        if torch.is_tensor(fields):
            physical = fields[
                :, :4, rows.to(fields.device), cols.to(fields.device)
            ].double()
            scales = torch.as_tensor(self._query_field_scales, device=physical.device)
            standardized = physical / scales.reshape(1, 4, 1)
        else:
            physical = fields[:, :4, rows.numpy(), cols.numpy()]
            standardized = physical / self._query_field_scales.reshape(1, 4, 1)
        # Preserve the field-to-sensor conversion order of the full-source query stream.
        ratio = torch.as_tensor(
            self._query_field_scales / self.sensor_scales[:4], device=self.device
        )
        values = torch.as_tensor(standardized, device=self.device) * ratio.reshape(
            1, 4, 1
        )
        return values.reshape(len(fields), 160)

    def select_observations(self, master: torch.Tensor) -> torch.Tensor:
        return master if self._columns is None else master[:, self._columns]

    def _nominal_observations(self, master: torch.Tensor, seed: int) -> torch.Tensor:
        generator = torch.Generator(device=self.device).manual_seed(seed)
        noise = torch.randn(
            master.shape, generator=generator, device=self.device, dtype=torch.float32
        )
        return self.select_observations(
            master + self.task.observation_noise_std * noise
        )

    def generate_observations(
        self, fields: np.ndarray | torch.Tensor, *, seed=None
    ) -> torch.Tensor:
        """Generate a target query, drawing noise on FPS40 before selecting a prefix."""
        return self._nominal_observations(
            self.master_clean_observations(fields),
            self.task.evaluation_seed if seed is None else seed,
        )

    def field_dataset(self, domain: str) -> BridgeFieldDataset:
        if domain == "S_val":
            return BridgeFieldDataset.load(
                self.data_root / "validation.npz", validation_ids=self.validation_ids
            )
        return BridgeFieldDataset.load(
            target_directory(self.data_root, domain) / "test.npz"
        )

    def load_fields(self, domain: str) -> np.ndarray:
        return self.field_dataset(domain).fields

    def context_record(self, domain: str, *, split="ctx") -> ObservationContext:
        if split not in ("ctx", "diag"):
            raise ValueError("Sensor-only splits are ctx and diag")
        directory = target_directory(self.data_root, domain)
        return ObservationContext.load(directory / f"{split}_obs.npz")

    def load_context(self, domain: str, *, noisy=True) -> torch.Tensor:
        clean = self.context_record(domain).standardized(
            self.sensor_scales, device=self.device
        )
        if noisy:
            return self._nominal_observations(clean, context_seed(domain))
        return self.select_observations(clean)

    def sensor_view(self, active_count: int) -> NestedSensorView:
        """Describe a nested sensor prefix without mutating this problem."""

        if self.task.sensor_layout != "fps40" or self.sensor_count != 40:
            raise ValueError("nested views require a fresh 40-sensor fps40 problem")
        columns = sensor_prefix_columns(
            active_count,
            self.sensor_count,
            len(self.task.observed_channels),
            device=self.device,
        )
        active_indices = self.sensor_indices[:active_count].clone()
        return NestedSensorView(
            self.sensor_count,
            int(active_count),
            len(self.task.observed_channels),
            columns,
            self.sensor_indices.clone(),
            active_indices,
            self.observation_indices.clone(),
            self.scoring_mask.clone(),
        )

    def with_sensor_count(self, active_count: int) -> ModalBridgeProblem:
        """Return a lightweight problem view for a nested sensor prefix."""

        view = self.sensor_view(active_count)
        restricted = copy.copy(self)
        restricted.task = replace(self.task, sensor_count=int(active_count))
        restricted.sensor_indices = view.active_sensor_indices
        restricted.observation_indices = self.observation_indices[view.columns]
        restricted._columns = view.columns
        restricted.observation_ratio = self.observation_ratio[view.columns]
        restricted.scoring_mask = unobserved_grid_mask(
            restricted.sensor_indices, grid_size=GRID_SIZE, device=self.device
        )
        restricted.training_observations = self.training_observations[
            :, view.columns
        ].contiguous()
        restricted.validation_observations = self.validation_observations[
            :, view.columns
        ].contiguous()
        return restricted
