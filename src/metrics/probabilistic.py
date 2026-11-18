"""Ensemble CRPS, quantiles, coverage, and spatial aggregation."""

from __future__ import annotations

from collections.abc import Iterable

import torch


def crps_from_sorted(
    sorted_ensemble: torch.Tensor, truth: torch.Tensor
) -> torch.Tensor:
    """Return the fair-ensemble CRPS along sample dimension 1.

    ``sorted_ensemble`` has shape ``[events, samples, ...]`` and ``truth`` has
    shape ``[events, ...]``. The spread term uses the finite-ensemble unbiased
    correction, so at least two members are required.
    """

    ensemble_size = sorted_ensemble.shape[1]
    if ensemble_size < 2:
        raise ValueError("CRPS requires at least two ensemble members")
    absolute_error = (
        sorted_ensemble - truth.unsqueeze(1)
    ).abs().mean(dim=1)
    rank_weights = (
        2.0
        * torch.arange(
            ensemble_size,
            device=sorted_ensemble.device,
            dtype=sorted_ensemble.dtype,
        )
        - ensemble_size
        + 1.0
    )
    rank_weights = rank_weights.view(
        1, ensemble_size, *[1] * (sorted_ensemble.ndim - 2)
    )
    pairwise_spread = 2.0 / (ensemble_size * (ensemble_size - 1)) * (
        rank_weights * sorted_ensemble
    ).sum(dim=1)
    return absolute_error - 0.5 * pairwise_spread


def crps_ensemble(ensemble: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
    """Sort an ensemble and return its fair-ensemble CRPS."""

    sorted_ensemble = ensemble.sort(dim=1).values
    return crps_from_sorted(sorted_ensemble, truth)


def quantiles_from_sorted(
    sorted_ensemble: torch.Tensor, probabilities: Iterable[float]
) -> dict[float, torch.Tensor]:
    """Linearly interpolate requested quantiles from a sorted ensemble."""

    ensemble_size = sorted_ensemble.shape[1]
    quantiles: dict[float, torch.Tensor] = {}
    for probability in probabilities:
        position = float(probability) * (ensemble_size - 1)
        lower_index = int(position)
        fraction = position - lower_index
        upper_index = min(lower_index + 1, ensemble_size - 1)
        quantiles[probability] = (
            sorted_ensemble[:, lower_index] * (1.0 - fraction)
            + sorted_ensemble[:, upper_index] * fraction
        )
    return quantiles


def coverage_from_sorted(
    sorted_ensemble: torch.Tensor,
    truth: torch.Tensor,
    levels: Iterable[float] = (0.5, 0.9),
) -> dict[float, torch.Tensor]:
    """Return central-interval coverage flags for a sorted ensemble."""

    requested = tuple(float(level) for level in levels)
    probabilities = sorted(
        {(1.0 - level) / 2.0 for level in requested}
        | {(1.0 + level) / 2.0 for level in requested}
    )
    quantiles = quantiles_from_sorted(sorted_ensemble, probabilities)
    return {
        level: (
            (truth >= quantiles[(1.0 - level) / 2.0])
            & (truth <= quantiles[(1.0 + level) / 2.0])
        )
        for level in requested
    }


def coverage_flags(
    ensemble: torch.Tensor,
    truth: torch.Tensor,
    levels: Iterable[float] = (0.5, 0.9),
) -> dict[float, torch.Tensor]:
    """Return central-interval coverage flags using PyTorch quantiles."""

    output: dict[float, torch.Tensor] = {}
    for level in levels:
        level = float(level)
        lower = torch.quantile(ensemble, (1.0 - level) / 2.0, dim=1)
        upper = torch.quantile(ensemble, (1.0 + level) / 2.0, dim=1)
        output[level] = (truth >= lower) & (truth <= upper)
    return output


def channel_pixel_sum_count(
    values: torch.Tensor, spatial_mask: torch.Tensor
) -> tuple[torch.Tensor, int]:
    """Sum ``[events, channels, x, y]`` values over selected spatial points."""

    selected = values.float()[:, :, spatial_mask]
    count = selected.shape[0] * selected.shape[2]
    return selected.sum(dim=(0, 2)), count


__all__ = [
    "channel_pixel_sum_count",
    "coverage_flags",
    "coverage_from_sorted",
    "crps_ensemble",
    "crps_from_sorted",
    "quantiles_from_sorted",
]
