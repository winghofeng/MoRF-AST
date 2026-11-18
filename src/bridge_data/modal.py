"""Modal representation of standardized full-field bridge responses."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np
import torch

_GRAM_POD_THRESHOLD_BYTES = 4 * 1024**3


@dataclass(frozen=True)
class ModalBasis:
    """POD basis and source coefficient variances.

    ``mean`` has shape ``[n_field_dofs]``, ``modes`` has shape
    ``[n_field_dofs, n_modes]``, and ``variances`` has shape ``[n_modes]``.
    Coefficients are normalized to unit source variance:

    ``c = ((z - mean) @ modes) / sqrt(variances)``.
    """

    mean: torch.Tensor
    modes: torch.Tensor
    variances: torch.Tensor
    cumulative_energy: torch.Tensor

    def __post_init__(self) -> None:
        if self.mean.ndim != 1:
            raise ValueError("mean must be one-dimensional")
        if self.modes.ndim != 2 or self.modes.shape[0] != self.mean.numel():
            raise ValueError("modes must have shape [mean.size, n_modes]")
        n_modes = self.modes.shape[1]
        if self.variances.shape != (n_modes,):
            raise ValueError("variances must contain one value per mode")
        if self.cumulative_energy.shape != (n_modes,):
            raise ValueError("cumulative_energy must contain one value per mode")
        if not torch.all(torch.isfinite(self.variances)) or torch.any(
            self.variances <= 0
        ):
            raise ValueError("modal variances must be finite and positive")

    @property
    def dimension(self) -> int:
        return int(self.modes.shape[1])

    @property
    def retained_energy(self) -> float:
        return float(self.cumulative_energy[-1])

    def encode(self, standardized_fields: torch.Tensor) -> torch.Tensor:
        """Project standardized fields with any leading batch dimensions."""

        if standardized_fields.shape[-1] == self.mean.numel():
            leading_shape = standardized_fields.shape[:-1]
        elif standardized_fields.ndim >= 3 and int(
            np.prod(standardized_fields.shape[-3:])
        ) == self.mean.numel():
            leading_shape = standardized_fields.shape[:-3]
        else:
            raise ValueError(
                "standardized_fields must end in flattened field DOFs or a "
                "[channel, row, column] field shape"
            )
        flattened = standardized_fields.reshape(-1, self.mean.numel()).to(
            device=self.mean.device, dtype=self.mean.dtype
        )
        coefficients = (
            flattened @ self.modes - (self.mean @ self.modes)[None]
        ) / self.variances.sqrt()
        return coefficients.reshape(*leading_shape, self.dimension)

    def decode(
        self,
        coefficients: torch.Tensor,
        *,
        field_shape: tuple[int, int, int] | None = None,
    ) -> torch.Tensor:
        """Decode normalized coefficients to standardized response fields."""

        flattened_coefficients = coefficients.reshape(-1, self.dimension).to(
            device=self.mean.device, dtype=self.mean.dtype
        )
        flattened_fields = self.mean[None] + (
            flattened_coefficients * self.variances.sqrt()
        ) @ self.modes.T
        if field_shape is None:
            return flattened_fields.reshape(*coefficients.shape[:-1], -1)
        if int(np.prod(field_shape)) != self.mean.numel():
            raise ValueError(
                f"field_shape {field_shape} does not match {self.mean.numel()} DOFs"
            )
        return flattened_fields.reshape(*coefficients.shape[:-1], *field_shape)

    def to(
        self,
        device: str | torch.device,
        *,
        dtype: torch.dtype | None = None,
    ) -> "ModalBasis":
        """Return a basis moved to ``device`` without changing its schema."""

        def moved(value: torch.Tensor) -> torch.Tensor:
            return value.to(device=device, dtype=dtype or value.dtype)

        return ModalBasis(
            moved(self.mean),
            moved(self.modes),
            moved(self.variances),
            moved(self.cumulative_energy),
        )

    def checkpoint(self) -> dict[str, torch.Tensor]:
        """Return the POD mean, modes, variances, and cumulative energy."""

        return {
            "mu": self.mean,
            "V": self.modes,
            "sig2": self.variances,
            "energy": self.cumulative_energy,
        }

    @classmethod
    def from_checkpoint(
        cls,
        payload: Mapping[str, Any],
        *,
        device: str | torch.device | None = None,
    ) -> "ModalBasis":
        required = {"mu", "V", "sig2", "energy"}
        missing = required.difference(payload)
        if missing:
            raise ValueError(f"POD checkpoint is missing {sorted(missing)}")
        tensors = {
            key: torch.as_tensor(payload[key]).to(device=device)
            for key in required
        }
        return cls(
            tensors["mu"], tensors["V"], tensors["sig2"], tensors["energy"]
        )


def _fit_gram_basis(
    fields: np.ndarray | torch.Tensor,
    dimension: int,
    device: str | torch.device,
    *,
    chunk_size: int = 1024,
) -> ModalBasis:
    values = fields.detach().cpu().numpy() if torch.is_tensor(fields) else np.asarray(fields)
    event_count, dof_count = values.shape
    mean = torch.as_tensor(values.mean(axis=0), dtype=torch.float64, device=device)
    bounds = [
        (start, min(start + chunk_size, event_count))
        for start in range(0, event_count, chunk_size)
    ]

    def block(index: int) -> torch.Tensor:
        start, stop = bounds[index]
        return (
            torch.as_tensor(values[start:stop], dtype=torch.float64, device=device)
            - mean[None]
        )

    gram = torch.zeros(
        event_count, event_count, dtype=torch.float64, device=device
    )
    for row_index, (row_start, row_stop) in enumerate(bounds):
        row = block(row_index)
        for column_index in range(row_index, len(bounds)):
            column_start, column_stop = bounds[column_index]
            column = row if column_index == row_index else block(column_index)
            product = row @ column.T
            gram[row_start:row_stop, column_start:column_stop] = product
            if column_index != row_index:
                gram[column_start:column_stop, row_start:row_stop] = product.T

    eigenvalues, eigenvectors = np.linalg.eigh(gram.cpu().numpy())
    eigenvalues = eigenvalues[::-1].copy()
    eigenvectors = eigenvectors[:, ::-1].copy()
    retained = min(int(dimension), event_count - 1)
    retained_values = np.clip(eigenvalues[:retained], 1e-30, None)
    variances = torch.as_tensor(
        retained_values / (event_count - 1), dtype=torch.float64, device=device
    )
    total_variance = float(eigenvalues.clip(min=0.0).sum()) / (event_count - 1)
    cumulative_energy = torch.cumsum(variances, 0) / total_variance
    weighted_vectors = torch.as_tensor(
        eigenvectors[:, :retained] / np.sqrt(retained_values)[None, :],
        dtype=torch.float64,
        device=device,
    )
    modes = torch.zeros(
        dof_count, retained, dtype=torch.float64, device=device
    )
    for index, (start, stop) in enumerate(bounds):
        modes += block(index).T @ weighted_vectors[start:stop]
    if torch.cuda.is_available() and torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
    return ModalBasis(mean, modes.contiguous(), variances, cumulative_energy)


def _fit_randomized_basis(
    fields: np.ndarray | torch.Tensor,
    dimension: int,
    device: str | torch.device,
) -> ModalBasis:
    values = torch.as_tensor(fields, dtype=torch.float64, device=device).reshape(
        len(fields), -1
    )
    event_count = values.shape[0]
    mean = values.mean(0)
    centered = values - mean
    rank = min(int(dimension) + 16, event_count - 1, centered.shape[1])
    _, singular_values, modes = torch.svd_lowrank(centered, q=rank, niter=6)
    retained = min(int(dimension), modes.shape[1])
    variances = singular_values[:retained] ** 2 / (event_count - 1)
    total_variance = (centered**2).sum() / (event_count - 1)
    cumulative_energy = torch.cumsum(variances, 0) / total_variance
    return ModalBasis(
        mean,
        modes[:, :retained].contiguous(),
        variances,
        cumulative_energy,
    )


def fit_modal_basis(
    standardized_fields: np.ndarray | torch.Tensor,
    dimension: int,
    device: str | torch.device = "cpu",
) -> ModalBasis:
    """Fit a POD basis to source-standardized fields."""

    if dimension <= 0:
        raise ValueError("dimension must be positive")
    shape = standardized_fields.shape
    if len(shape) < 2 or shape[0] < 2:
        raise ValueError("at least two field samples are required")
    flattened = standardized_fields.reshape(shape[0], -1)
    input_bytes = int(flattened.shape[0] * flattened.shape[1] * 8)
    if input_bytes > _GRAM_POD_THRESHOLD_BYTES and torch.device(device).type == "cuda":
        return _fit_gram_basis(flattened, dimension, device)
    try:
        return _fit_randomized_basis(flattened, dimension, device)
    except (torch.cuda.OutOfMemoryError, RuntimeError) as error:
        message = str(error).lower()
        recoverable = isinstance(error, torch.cuda.OutOfMemoryError) or (
            "cusolver" in message or "alloc" in message
        )
        if not recoverable:
            raise
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return _fit_gram_basis(flattened, dimension, device)


__all__ = ["ModalBasis", "fit_modal_basis"]
