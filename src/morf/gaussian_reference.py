"""Analytic linear-Gaussian reference posterior used by MoRF."""

from __future__ import annotations

from dataclasses import dataclass

import torch


def _floating_tensor(value, *, like: torch.Tensor | None = None) -> torch.Tensor:
    if like is None:
        tensor = torch.as_tensor(value)
        if not tensor.is_floating_point():
            tensor = tensor.to(torch.get_default_dtype())
        return tensor
    return torch.as_tensor(value, dtype=like.dtype, device=like.device)


@dataclass(frozen=True)
class GaussianMoments:
    """Mean and covariance of a Gaussian posterior."""

    mean: torch.Tensor
    covariance: torch.Tensor


class GaussianReference:
    r"""Closed-form posterior for a linear-Gaussian observation model.

    .. math::

       c \sim \mathcal{N}(m, \operatorname{diag}(v)), \qquad
       y = b + A c + \epsilon, \quad
       \epsilon \sim \mathcal{N}(0, \operatorname{diag}(\sigma^2)).

    ``prior_mean`` and ``prior_variance`` have shape ``(n_modes,)``.
    ``observation_matrix`` has shape ``(n_observations, n_modes)`` and
    ``observation_offset`` has shape ``(n_observations,)``. ``noise_std``
    accepts a scalar or one value per observation. Matrix factorizations
    are computed once at construction.
    """

    def __init__(
        self,
        *,
        prior_mean: torch.Tensor,
        prior_variance: torch.Tensor,
        observation_matrix: torch.Tensor,
        noise_std: torch.Tensor | float,
        observation_offset: torch.Tensor | None = None,
    ) -> None:
        matrix = _floating_tensor(observation_matrix)
        if matrix.ndim != 2:
            raise ValueError(
                "observation_matrix must have shape (n_observations, n_modes)"
            )
        mean = _floating_tensor(prior_mean, like=matrix)
        variance = _floating_tensor(prior_variance, like=matrix)
        if mean.ndim != 1 or variance.ndim != 1:
            raise ValueError("prior_mean and prior_variance must be one-dimensional")
        if mean.shape != variance.shape or mean.numel() != matrix.shape[1]:
            raise ValueError(
                "prior tensors must match the modal dimension of "
                "observation_matrix"
            )
        if not torch.isfinite(mean).all() or not torch.isfinite(variance).all():
            raise ValueError("prior parameters must be finite")
        if torch.any(variance <= 0):
            raise ValueError("prior_variance must be strictly positive")
        if not torch.isfinite(matrix).all():
            raise ValueError("observation_matrix must be finite")

        n_observations = matrix.shape[0]
        noise = _floating_tensor(noise_std, like=matrix)
        if noise.ndim == 0:
            noise = noise.expand(n_observations).clone()
        if noise.shape != (n_observations,):
            raise ValueError("noise_std must be scalar or have shape (n_observations,)")
        if not torch.isfinite(noise).all() or torch.any(noise <= 0):
            raise ValueError("noise_std must be finite and strictly positive")

        if observation_offset is None:
            offset = torch.zeros(n_observations, dtype=matrix.dtype, device=matrix.device)
        else:
            offset = _floating_tensor(observation_offset, like=matrix)
        if offset.shape != (n_observations,) or not torch.isfinite(offset).all():
            raise ValueError(
                "observation_offset must be finite with shape (n_observations,)"
            )

        self.prior_mean = mean
        self.prior_variance = variance
        self.observation_matrix = matrix
        self.noise_std = noise
        self.observation_offset = offset
        self._prepare_posterior()

    def _prepare_posterior(self) -> None:
        # Conditioning subtracts nearly equal matrices for well-observed modes.
        # Factor in double precision before returning tensors in the caller's dtype.
        matrix = self.observation_matrix.double()
        variance = self.prior_variance.double()
        n_observations, n_modes = matrix.shape
        eye_modes = torch.eye(n_modes, dtype=matrix.dtype, device=matrix.device)
        noise_covariance = torch.diag(self.noise_std.double().square())
        weighted_transpose = variance[:, None] * matrix.T
        observation_covariance = matrix @ weighted_transpose + noise_covariance
        gain = weighted_transpose @ torch.linalg.inv(
            observation_covariance
            + 1e-12
            * torch.eye(
                n_observations, dtype=matrix.dtype, device=matrix.device
            )
        )
        posterior_covariance = torch.diag(variance) - gain @ (
            matrix * variance[None, :]
        )
        posterior_covariance = (
            0.5 * (posterior_covariance + posterior_covariance.T)
            + 1e-9 * eye_modes
        )

        self.gain = gain.to(self.dtype)
        self.posterior_covariance = posterior_covariance.to(self.dtype)
        self.posterior_cholesky = torch.linalg.cholesky(posterior_covariance).to(self.dtype)
        self.observation_covariance = observation_covariance.to(self.dtype)
        self.observation_mean = (
            self.observation_offset.double() + matrix @ self.prior_mean.double()
        ).to(self.dtype)

    @classmethod
    def standard_normal(
        cls,
        observation_matrix: torch.Tensor,
        noise_std: torch.Tensor | float,
        *,
        observation_offset: torch.Tensor | None = None,
    ) -> "GaussianReference":
        r"""Construct a reference with a standard-normal modal prior.

        Use the observation operator for POD coefficients scaled to unit variance.
        """

        matrix = _floating_tensor(observation_matrix)
        dimension = matrix.shape[1] if matrix.ndim == 2 else 0
        return cls(
            prior_mean=torch.zeros(dimension, dtype=matrix.dtype, device=matrix.device),
            prior_variance=torch.ones(
                dimension, dtype=matrix.dtype, device=matrix.device
            ),
            observation_matrix=matrix,
            noise_std=noise_std,
            observation_offset=observation_offset,
        )

    @property
    def dimension(self) -> int:
        """Number of modal coefficients."""

        return int(self.observation_matrix.shape[1])

    @property
    def n_observations(self) -> int:
        """Number of scalar observations per event."""

        return int(self.observation_matrix.shape[0])

    @property
    def device(self) -> torch.device:
        return self.observation_matrix.device

    @property
    def dtype(self) -> torch.dtype:
        return self.observation_matrix.dtype

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> "GaussianReference":
        """Return an equivalent reference on another device or dtype."""

        target_dtype = dtype or self.dtype
        return GaussianReference(
            prior_mean=self.prior_mean.to(device=device, dtype=target_dtype),
            prior_variance=self.prior_variance.to(device=device, dtype=target_dtype),
            observation_matrix=self.observation_matrix.to(
                device=device, dtype=target_dtype
            ),
            noise_std=self.noise_std.to(device=device, dtype=target_dtype),
            observation_offset=self.observation_offset.to(
                device=device, dtype=target_dtype
            ),
        )

    def _observations(self, observations: torch.Tensor) -> tuple[torch.Tensor, bool]:
        observations = torch.as_tensor(
            observations, dtype=self.dtype, device=self.device
        )
        squeezed = observations.ndim == 1
        if squeezed:
            observations = observations.unsqueeze(0)
        if observations.ndim != 2 or observations.shape[1] != self.n_observations:
            raise ValueError(
                "observations must have shape "
                f"(batch, {self.n_observations}); got {tuple(observations.shape)}"
            )
        return observations, squeezed

    def posterior_mean(self, observations: torch.Tensor) -> torch.Tensor:
        """Return ``E[c | y]`` for one observation or a batch."""

        values, squeezed = self._observations(observations)
        residual = values - self.observation_mean[None, :]
        result = self.prior_mean[None, :] + residual @ self.gain.T
        return result[0] if squeezed else result

    def posterior_moments(self, observations: torch.Tensor) -> GaussianMoments:
        """Return analytic posterior mean and shared covariance."""

        return GaussianMoments(
            mean=self.posterior_mean(observations),
            covariance=self.posterior_covariance,
        )

    def observation_residual(self, observations: torch.Tensor) -> torch.Tensor:
        """Center observations by their source-reference expectation."""

        values, squeezed = self._observations(observations)
        result = values - self.observation_mean[None, :]
        return result[0] if squeezed else result

    def whiten(
        self, coefficients: torch.Tensor, posterior_mean: torch.Tensor
    ) -> torch.Tensor:
        """Whiten ``coefficients - posterior_mean`` by the posterior Cholesky.

        Both inputs must end in ``n_modes`` and be broadcast-compatible.  The
        returned tensor has the broadcast shape of the inputs.
        """

        coefficients = torch.as_tensor(
            coefficients, dtype=self.dtype, device=self.device
        )
        posterior_mean = torch.as_tensor(
            posterior_mean, dtype=self.dtype, device=self.device
        )
        if coefficients.shape[-1:] != (self.dimension,):
            raise ValueError("coefficients have the wrong modal dimension")
        delta = coefficients - posterior_mean
        shape = delta.shape
        flat = delta.reshape(-1, self.dimension)
        white = torch.linalg.solve_triangular(
            self.posterior_cholesky, flat.T, upper=False
        ).T
        return white.reshape(shape)

    def color(self, whitened_residuals: torch.Tensor) -> torch.Tensor:
        """Apply the posterior Cholesky to whitened residuals."""

        residuals = torch.as_tensor(
            whitened_residuals, dtype=self.dtype, device=self.device
        )
        if residuals.shape[-1:] != (self.dimension,):
            raise ValueError("whitened_residuals have the wrong modal dimension")
        return residuals @ self.posterior_cholesky.T

    def add_observation_noise(
        self, observations: torch.Tensor, *, generator: torch.Generator
    ) -> torch.Tensor:
        """Add independent measurement noise using the configured standard deviation."""

        observations = torch.as_tensor(
            observations, dtype=self.dtype, device=self.device
        )
        if observations.shape[-1:] != (self.n_observations,):
            raise ValueError("observations have the wrong observation dimension")
        noise = torch.randn(
            observations.shape,
            generator=generator,
            device=self.device,
            dtype=self.dtype,
        )
        return observations + noise * self.noise_std

    @torch.no_grad()
    def sample(
        self,
        observations: torch.Tensor,
        *,
        n_samples: int,
        seed: int,
    ) -> torch.Tensor:
        """Draw analytic posterior samples with shape ``(batch, samples, modes)``."""

        if n_samples <= 0:
            raise ValueError("n_samples must be positive")
        values, _ = self._observations(observations)
        mean = self.posterior_mean(values)
        generator = torch.Generator(device=self.device)
        generator.manual_seed(int(seed))
        standard = torch.randn(
            len(values),
            n_samples,
            self.dimension,
            generator=generator,
            dtype=self.dtype,
            device=self.device,
        )
        return mean[:, None, :] + self.color(standard)
