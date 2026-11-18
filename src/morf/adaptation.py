"""Observation-only posterior scale adaptation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .gaussian_reference import GaussianReference
from .types import PosteriorSamples

_DTYPE = torch.float64
_BURES_RELATIVE_JITTER = 1e-12


def _positive_finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and positive, got {value!r}")
    return value


def _stable_spd_factors(
    matrix: torch.Tensor,
    *,
    name: str,
    relative_jitter: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return stable symmetric square-root and inverse-square-root factors."""

    covariance = torch.as_tensor(matrix)
    if (
        covariance.ndim != 2
        or covariance.shape[0] != covariance.shape[1]
    ):
        raise ValueError(f"{name} must be a square matrix")
    if not covariance.is_floating_point():
        raise TypeError(f"{name} must have a floating-point dtype")
    if not torch.isfinite(covariance).all():
        raise ValueError(f"{name} must be finite")
    covariance = 0.5 * (covariance + covariance.T)
    eigenvalues, eigenvectors = torch.linalg.eigh(covariance)
    finfo = torch.finfo(covariance.dtype)
    scale = eigenvalues.abs().amax().clamp_min(finfo.tiny)
    numerical_floor = max(
        float(relative_jitter),
        32.0 * finfo.eps * covariance.shape[0],
    )
    floor = numerical_floor * scale
    if eigenvalues.min() < -floor:
        raise ValueError(f"{name} must be positive semidefinite")
    # Clamping is an eigenbasis jitter: it regularizes only directions whose
    # variance is too small to invert reliably at the working precision.
    regularized = eigenvalues.clamp_min(floor)
    root = (eigenvectors * regularized.sqrt()[None, :]) @ eigenvectors.T
    inverse_root = (
        eigenvectors * regularized.rsqrt()[None, :]
    ) @ eigenvectors.T
    return 0.5 * (root + root.T), 0.5 * (
        inverse_root + inverse_root.T
    )


def bures_transport_matrix(
    source_covariance: torch.Tensor,
    target_covariance: torch.Tensor,
    *,
    relative_jitter: float = _BURES_RELATIVE_JITTER,
) -> torch.Tensor:
    r"""Return the Gaussian Wasserstein-2 source-to-target linear map.

    For source covariance :math:`C_s` and target covariance :math:`C_t`,
    this computes the symmetric positive map

    .. math::

       A = C_s^{-1/2}
           (C_s^{1/2} C_t C_s^{1/2})^{1/2}
           C_s^{-1/2},

    for which :math:`A C_s A^\mathsf{T} = C_t`.  Symmetric eigendecomposition
    with a relative eigenvalue floor keeps nearly singular inputs finite.
    """

    relative_jitter = _positive_finite(
        "relative_jitter", relative_jitter
    )
    source = torch.as_tensor(source_covariance)
    target = torch.as_tensor(
        target_covariance,
        dtype=source.dtype,
        device=source.device,
    )
    if source.shape != target.shape:
        raise ValueError(
            "source_covariance and target_covariance must have the same shape"
        )
    source_root, source_inverse_root = _stable_spd_factors(
        source,
        name="source_covariance",
        relative_jitter=relative_jitter,
    )
    target_root, _ = _stable_spd_factors(
        target,
        name="target_covariance",
        relative_jitter=relative_jitter,
    )
    # Form the middle covariance from the regularized target.
    regularized_target = target_root @ target_root.T
    middle = source_root @ regularized_target @ source_root
    middle = 0.5 * (middle + middle.T)
    if not torch.isfinite(middle).all():
        raise ValueError("Bures middle covariance must be finite")
    eigenvalues, eigenvectors = torch.linalg.eigh(middle)
    finfo = torch.finfo(middle.dtype)
    tolerance = max(
        relative_jitter, 32.0 * finfo.eps * middle.shape[0]
    ) * eigenvalues.abs().amax().clamp_min(finfo.tiny)
    if eigenvalues.min() < -tolerance:
        raise ValueError("Bures middle covariance must be positive semidefinite")
    # A square root needs no positive floor or inverse.
    middle_root = (
        eigenvectors * eigenvalues.clamp_min(0.0).sqrt()[None, :]
    ) @ eigenvectors.T
    middle_root = 0.5 * (middle_root + middle_root.T)
    transport = source_inverse_root @ middle_root @ source_inverse_root
    return 0.5 * (transport + transport.T)


@dataclass(frozen=True)
class AdaptationFit:
    """Scale estimates and gate decision fitted from context observations."""

    variance_scale: float
    gate_scale: float
    apply_transport: bool
    n_context: int
    has_context: bool = True

    def __post_init__(self) -> None:
        _positive_finite("variance_scale", self.variance_scale)
        _positive_finite("gate_scale", self.gate_scale)
        if self.n_context < 0:
            raise ValueError("n_context must be nonnegative")
        if self.has_context != (self.n_context > 0):
            raise ValueError("has_context must agree with n_context")


def _generalized_eigen_preparation(
    signal_covariance: torch.Tensor, noise_covariance: torch.Tensor
) -> dict[str, torch.Tensor | float | int]:
    noise_eigenvalues, noise_eigenvectors = torch.linalg.eigh(
        0.5 * (noise_covariance + noise_covariance.T)
    )
    noise_eigenvalues = noise_eigenvalues.clamp_min(1e-30)
    inverse_half_noise = (
        noise_eigenvectors
        * noise_eigenvalues.rsqrt()[None, :]
        @ noise_eigenvectors.T
    )
    normalized = inverse_half_noise @ (
        0.5 * (signal_covariance + signal_covariance.T)
    ) @ inverse_half_noise
    eigenvalues, eigenvectors = torch.linalg.eigh(
        0.5 * (normalized + normalized.T)
    )
    return {
        "projection": eigenvectors.T @ inverse_half_noise,
        "eigenvalues": eigenvalues.clamp_min(0.0),
        "noise_logdet": float(noise_eigenvalues.log().sum()),
        "dimension": signal_covariance.shape[0],
    }


@torch.no_grad()
def _fit_scale(
    preparation: dict[str, torch.Tensor | float | int],
    observations: torch.Tensor,
    observation_mean: torch.Tensor,
    *,
    grid_low: float = -3.0,
    grid_high: float = 2.0,
    grid_size: int = 1000,
) -> float:
    eigenvalues = preparation["eigenvalues"]
    projection = preparation["projection"]
    assert isinstance(eigenvalues, torch.Tensor)
    assert isinstance(projection, torch.Tensor)
    grid = torch.logspace(
        grid_low,
        grid_high,
        grid_size,
        dtype=_DTYPE,
        device=eigenvalues.device,
    )
    transformed = projection @ (
        observations.to(_DTYPE) - observation_mean[None, :]
    ).T
    mean_squared = transformed.square().mean(dim=1)
    denominator = 1.0 + grid[:, None] * eigenvalues[None, :]
    nll = 0.5 * (
        (mean_squared[None, :] / denominator).sum(dim=1)
        + denominator.log().sum(dim=1)
        + float(preparation["noise_logdet"])
        + int(preparation["dimension"]) * math.log(2.0 * math.pi)
    )
    return float(grid[int(nll.argmin())])


@torch.no_grad()
def _fit_weighted_scale(
    preparation: dict[str, torch.Tensor | float | int],
    observations: torch.Tensor,
    observation_mean: torch.Tensor,
    weights: torch.Tensor,
    *,
    grid_low: float = -3.0,
    grid_high: float = 2.0,
    grid_size: int = 1000,
) -> float:
    """Weighted counterpart of :func:`_fit_scale` for causal context windows."""

    eigenvalues = preparation["eigenvalues"]
    projection = preparation["projection"]
    assert isinstance(eigenvalues, torch.Tensor)
    assert isinstance(projection, torch.Tensor)
    normalized_weights = weights / weights.sum()
    grid = torch.logspace(
        grid_low,
        grid_high,
        grid_size,
        dtype=_DTYPE,
        device=eigenvalues.device,
    )
    transformed = projection @ (
        observations.to(_DTYPE) - observation_mean[None, :]
    ).T
    weighted_square = (
        transformed.square() * normalized_weights[None, :]
    ).sum(dim=1)
    denominator = 1.0 + grid[:, None] * eigenvalues[None, :]
    objective = 0.5 * (
        (weighted_square[None, :] / denominator).sum(dim=1)
        + denominator.log().sum(dim=1)
        + float(preparation["noise_logdet"])
        + int(preparation["dimension"]) * math.log(2.0 * math.pi)
    )
    return float(grid[int(objective.argmin())])


class ScaleTransportAdapter:
    r"""Fit context-conditioned posterior spread transport.

    Sensor observations determine a prior variance scale. A second estimate
    includes the observation-space truncation covariance and controls the
    gate ``abs(log(gate_scale)) > log(equivalence_band)``. The symmetric
    Gaussian Wasserstein-2 map transforms deviations from each event's
    empirical mean, preserving that mean to floating-point precision.
    """

    def __init__(
        self,
        reference: GaussianReference,
        *,
        truncation_covariance: torch.Tensor,
        equivalence_band: float = 1.25,
    ) -> None:
        equivalence_band = _positive_finite(
            "equivalence_band", equivalence_band
        )
        if equivalence_band <= 1.0:
            raise ValueError("equivalence_band must be greater than one")
        self.equivalence_band = equivalence_band
        self.reference = reference.to(dtype=_DTYPE)
        truncation = torch.as_tensor(
            truncation_covariance,
            dtype=_DTYPE,
            device=self.reference.device,
        )
        expected = (self.reference.n_observations,) * 2
        if truncation.shape != expected:
            raise ValueError(
                f"truncation_covariance must have shape {expected}; "
                f"got {tuple(truncation.shape)}"
            )
        if not torch.isfinite(truncation).all():
            raise ValueError("truncation_covariance must be finite")
        truncation = 0.5 * (truncation + truncation.T)
        if torch.linalg.eigvalsh(truncation).min() < -1e-10:
            raise ValueError("truncation_covariance must be positive semidefinite")
        self.truncation_covariance = truncation

        matrix = self.reference.observation_matrix
        signal = matrix @ (
            self.reference.prior_variance[:, None] * matrix.T
        )
        noise = torch.diag(self.reference.noise_std.square()) + 1e-12 * torch.eye(
            self.reference.n_observations,
            dtype=_DTYPE,
            device=self.reference.device,
        )
        self._signal_covariance = signal
        self._noise_covariance = noise
        self._plain_preparation = _generalized_eigen_preparation(signal, noise)
        self._gate_preparation = _generalized_eigen_preparation(
            signal + truncation, noise
        )

    def gate_applies(self, gate_scale: float) -> bool:
        """Return the canonical log-symmetric equivalence-gate decision."""

        gate_scale = _positive_finite("gate_scale", gate_scale)
        return abs(math.log(gate_scale)) > math.log(self.equivalence_band)

    def identity_fit(self) -> AdaptationFit:
        """Return the exact no-context, no-transport fit."""

        return AdaptationFit(
            variance_scale=1.0,
            gate_scale=1.0,
            apply_transport=False,
            n_context=0,
            has_context=False,
        )

    @torch.no_grad()
    def fit(self, context_observations: torch.Tensor | None) -> AdaptationFit:
        """Estimate scales from a ``(n_context, n_observations)`` tensor."""

        if context_observations is None:
            return self.identity_fit()
        observations = torch.as_tensor(
            context_observations,
            dtype=_DTYPE,
            device=self.reference.device,
        )
        if observations.ndim != 2 or observations.shape[1] != self.reference.n_observations:
            raise ValueError(
                "context_observations must have shape "
                f"(n_context, {self.reference.n_observations})"
            )
        if len(observations) == 0:
            return self.identity_fit()
        if not torch.isfinite(observations).all():
            raise ValueError("context_observations must be finite")
        variance_scale = _fit_scale(
            self._plain_preparation,
            observations,
            self.reference.observation_mean,
        )
        gate_scale = _fit_scale(
            self._gate_preparation,
            observations,
            self.reference.observation_mean,
        )
        return AdaptationFit(
            variance_scale=variance_scale,
            gate_scale=gate_scale,
            apply_transport=self.gate_applies(gate_scale),
            n_context=int(len(observations)),
            has_context=True,
        )

    @torch.no_grad()
    def fit_weighted(
        self,
        context_observations: torch.Tensor,
        weights: torch.Tensor,
    ) -> AdaptationFit:
        r"""Fit scales using positive per-event weights.

        Weights are normalized internally. Uniform weights use :meth:`fit`.
        ``n_context`` is the number of observed events.
        """

        observations = torch.as_tensor(
            context_observations,
            dtype=_DTYPE,
            device=self.reference.device,
        )
        event_weights = torch.as_tensor(
            weights,
            dtype=_DTYPE,
            device=self.reference.device,
        ).reshape(-1)
        expected = (len(observations),)
        if (
            observations.ndim != 2
            or observations.shape[1] != self.reference.n_observations
            or len(observations) == 0
        ):
            raise ValueError(
                "context_observations must have shape "
                f"(n_context > 0, {self.reference.n_observations})"
            )
        if event_weights.shape != expected:
            raise ValueError(f"weights must have shape {expected}")
        if not torch.isfinite(observations).all():
            raise ValueError("context_observations must be finite")
        if not torch.isfinite(event_weights).all() or (event_weights <= 0.0).any():
            raise ValueError("weights must be finite and positive")
        if torch.all(event_weights == event_weights[0]):
            return self.fit(observations)
        variance_scale = _fit_weighted_scale(
            self._plain_preparation,
            observations,
            self.reference.observation_mean,
            event_weights,
        )
        gate_scale = _fit_weighted_scale(
            self._gate_preparation,
            observations,
            self.reference.observation_mean,
            event_weights,
        )
        return AdaptationFit(
            variance_scale=variance_scale,
            gate_scale=gate_scale,
            apply_transport=self.gate_applies(gate_scale),
            n_context=int(len(observations)),
            has_context=True,
        )

    def _target_posterior_covariance(
        self, variance_scale: float
    ) -> torch.Tensor:
        variance = variance_scale * self.reference.prior_variance
        matrix = self.reference.observation_matrix
        weighted_transpose = variance[:, None] * matrix.T
        covariance = (
            matrix @ weighted_transpose
            + torch.diag(self.reference.noise_std.square())
            + 1e-12
            * torch.eye(
                self.reference.n_observations,
                dtype=_DTYPE,
                device=self.reference.device,
            )
        )
        gain = weighted_transpose @ torch.linalg.inv(covariance)
        posterior = torch.diag(variance) - gain @ (matrix * variance[None, :])
        posterior = (
            0.5 * (posterior + posterior.T)
            + 1e-9
            * torch.eye(
                self.reference.dimension,
                dtype=_DTYPE,
                device=self.reference.device,
            )
        )
        return posterior

    def ungated_transport_matrix(self, fit: AdaptationFit) -> torch.Tensor:
        """Return the source-to-target posterior covariance map."""

        self._validate_fit(fit)
        return bures_transport_matrix(
            self.reference.posterior_covariance,
            self._target_posterior_covariance(fit.variance_scale),
        )

    def _validate_fit(self, fit: AdaptationFit) -> None:
        expected = self.gate_applies(fit.gate_scale)
        if fit.apply_transport != expected:
            raise ValueError(
                "AdaptationFit.apply_transport is inconsistent with "
                f"gate_scale={fit.gate_scale} and equivalence_band="
                f"{self.equivalence_band}"
            )

    def transport_matrix(self, fit: AdaptationFit) -> torch.Tensor | None:
        """Return the active map or ``None`` when the identity gate is closed."""

        self._validate_fit(fit)
        if not fit.apply_transport:
            return None
        return self.ungated_transport_matrix(fit)

    @staticmethod
    def _coefficients(
        posterior: PosteriorSamples | torch.Tensor,
    ) -> tuple[torch.Tensor, bool]:
        if isinstance(posterior, PosteriorSamples):
            return posterior.coefficients, True
        if not isinstance(posterior, torch.Tensor):
            raise TypeError("posterior must be PosteriorSamples or a tensor")
        if posterior.ndim != 3:
            raise ValueError("posterior tensor must have shape (batch, samples, modes)")
        return posterior, False

    def apply_ungated(
        self,
        posterior: PosteriorSamples | torch.Tensor,
        fit: AdaptationFit,
    ) -> PosteriorSamples | torch.Tensor:
        """Apply spread transport irrespective of the gate decision."""

        coefficients, wrapped = self._coefficients(posterior)
        if coefficients.shape[-1] != self.reference.dimension:
            raise ValueError("posterior has the wrong modal dimension")
        matrix = self.ungated_transport_matrix(fit)
        mean = coefficients.mean(dim=1, keepdim=True)
        transformed = mean + (coefficients - mean).to(matrix.dtype) @ matrix.T
        if coefficients.dtype != transformed.dtype:
            # Preserve the input tensor's empirically rounded mean as well as
            # the mathematical mean when callers provide float32 samples.
            transformed = transformed + mean.to(transformed.dtype) - transformed.mean(
                dim=1, keepdim=True
            )
        return PosteriorSamples(transformed) if wrapped else transformed

    def apply(
        self,
        posterior: PosteriorSamples | torch.Tensor,
        fit: AdaptationFit,
    ) -> PosteriorSamples | torch.Tensor:
        """Apply gated transport, returning the input object when disabled."""

        self._validate_fit(fit)
        if not fit.apply_transport:
            return posterior
        return self.apply_ungated(posterior, fit)
