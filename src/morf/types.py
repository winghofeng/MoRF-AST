"""Tensor containers for MoRF posterior samples."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PosteriorSamples:
    r"""Posterior samples in modal-coefficient space.

    ``coefficients`` has shape ``(batch, n_samples, n_modes)`` and uses
    the coordinate system of the sampler's Gaussian reference.
    """

    coefficients: torch.Tensor

    def __post_init__(self) -> None:
        if not isinstance(self.coefficients, torch.Tensor):
            raise TypeError("coefficients must be a torch.Tensor")
        if self.coefficients.ndim != 3:
            raise ValueError(
                "coefficients must have shape (batch, n_samples, n_modes); "
                f"got {tuple(self.coefficients.shape)}"
            )
        if not self.coefficients.is_floating_point():
            raise TypeError("coefficients must have a floating-point dtype")

    @property
    def mean(self) -> torch.Tensor:
        """Empirical posterior mean with shape ``(batch, n_modes)``."""

        return self.coefficients.mean(dim=1)

    def to(self, *args, **kwargs) -> "PosteriorSamples":
        """Return a copy whose coefficient tensor follows ``Tensor.to``."""

        return PosteriorSamples(self.coefficients.to(*args, **kwargs))
