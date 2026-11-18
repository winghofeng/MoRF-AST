"""Closed-form Gaussian posterior baseline."""

from __future__ import annotations

import torch

from morf import GaussianReference, PosteriorSamples


class GaussianBaseline:
    """Draw modal coefficients from the analytic Gaussian posterior.

    Incoming observations have shape ``(batch, n_observations)``.  Returned
    coefficients have shape ``(batch, n_samples, n_modes)`` and are drawn
    using a local seeded generator.
    """

    def __init__(
        self,
        reference: GaussianReference,
        *,
        n_samples: int = 256,
        seed: int = 0,
    ) -> None:
        if n_samples <= 0:
            raise ValueError("n_samples must be positive")
        self.reference = reference
        self.n_samples = int(n_samples)
        self.sample_seed = int(seed) + 777

    @torch.no_grad()
    def sample_posterior(
        self,
        observations: torch.Tensor,
        *,
        n_samples: int | None = None,
        seed: int | None = None,
    ) -> PosteriorSamples:
        """Sample the closed-form reference posterior for each observation."""

        samples = self.reference.sample(
            observations,
            n_samples=self.n_samples if n_samples is None else int(n_samples),
            seed=self.sample_seed if seed is None else int(seed),
        )
        return PosteriorSamples(samples.contiguous())
