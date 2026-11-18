"Experiment-local covariance and posterior-mean transport variants."

from __future__ import annotations

import torch

from morf import GaussianReference

DTYPE = torch.float64


def posterior_factor(
    reference: GaussianReference, variance_scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    "Return gain and posterior Cholesky under an isotropic prior scale."

    matrix = reference.observation_matrix
    dimension = reference.dimension
    observations = reference.n_observations
    variance = torch.full(
        (dimension,), float(variance_scale), dtype=DTYPE, device=matrix.device
    )
    weighted_transpose = variance[:, None] * matrix.T
    covariance = (
        matrix @ weighted_transpose
        + torch.diag(reference.noise_std.square())
        + 1e-12 * torch.eye(observations, dtype=DTYPE, device=matrix.device)
    )
    gain = weighted_transpose @ torch.linalg.inv(covariance)
    posterior = torch.diag(variance) - gain @ (matrix * variance[None, :])
    posterior = 0.5 * (posterior + posterior.T) + 1e-9 * torch.eye(
        dimension, dtype=DTYPE, device=matrix.device
    )
    return gain, torch.linalg.cholesky(posterior)


def covariance(cholesky: torch.Tensor) -> torch.Tensor:
    return cholesky @ cholesky.T


def diagonal_map(source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    ratio = (
        torch.diagonal(target) / torch.diagonal(source).clamp_min(1e-30)
    ).clamp_min(0.0)
    return torch.diag(ratio.sqrt())


def spread_transport(coefficients: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    mean = coefficients.mean(dim=1, keepdim=True)
    return mean + (coefficients - mean).to(matrix.dtype) @ matrix.T


def replace_mean(
    coefficients: torch.Tensor,
    matrix: torch.Tensor,
    target_mean: torch.Tensor,
) -> torch.Tensor:
    sample_mean = coefficients.mean(dim=1, keepdim=True)
    return (
        target_mean[:, None, :].to(matrix.dtype)
        + (coefficients - sample_mean).to(matrix.dtype) @ matrix.T
    )


@torch.no_grad()
def empirical_covariance(
    coefficients: torch.Tensor, *, regularization: float = 1e-6
) -> torch.Tensor:
    dimension = coefficients.shape[-1]
    centered = (coefficients - coefficients.mean(1, keepdim=True)).to(DTYPE)
    flattened = centered.reshape(-1, dimension)
    covariance_matrix = flattened.T @ flattened / len(flattened)
    return 0.5 * (covariance_matrix + covariance_matrix.T) + regularization * torch.eye(
        dimension, dtype=DTYPE, device=coefficients.device
    )


def base_aware_map(
    target_cholesky: torch.Tensor, empirical: torch.Tensor
) -> torch.Tensor:
    return target_cholesky @ torch.linalg.inv(torch.linalg.cholesky(empirical))


def target_mean(
    reference: GaussianReference,
    target_gain: torch.Tensor,
    observations: torch.Tensor,
) -> torch.Tensor:
    residual = observations.to(DTYPE) - reference.observation_offset[None, :]
    return residual @ target_gain.T


def _posterior_covariance(
    adapter,
    *,
    variance_scale: float,
    truncation_scale: float,
) -> torch.Tensor:
    "Posterior covariance for a selected prior and truncation scale."

    reference = adapter.reference
    matrix = reference.observation_matrix
    dimension = reference.dimension
    observations = reference.n_observations
    variance = float(variance_scale) * reference.prior_variance
    weighted_transpose = variance[:, None] * matrix.T
    covariance = (
        matrix @ weighted_transpose
        + torch.diag(reference.noise_std.square())
        + float(truncation_scale) * adapter.truncation_covariance
        + 1e-12 * torch.eye(observations, dtype=DTYPE, device=matrix.device)
    )
    gain = weighted_transpose @ torch.linalg.inv(covariance)
    posterior = torch.diag(variance) - gain @ (matrix * variance[None, :])
    posterior = 0.5 * (posterior + posterior.T) + 1e-9 * torch.eye(
        dimension, dtype=DTYPE, device=matrix.device
    )
    return posterior


def ablation_samples(base, observations, reference, adapter, fit, context_coefficients):
    "Yield mean and spread ablations."
    from morf import bures_transport_matrix

    source = reference.posterior_covariance
    gain, target_factor = posterior_factor(reference, fit.variance_scale)
    target = covariance(target_factor)
    bures = bures_transport_matrix(source, target)
    target_mu = target_mean(reference, gain, observations)
    source_mu = reference.posterior_mean(observations)
    mean = base.mean(1)
    yield "base", base
    yield "mean_preserving", spread_transport(base, bures)
    yield "gaussian_mean", replace_mean(base, bures, target_mu)
    yield (
        "rotated_mean",
        target_mu[:, None, :] + (base - source_mu[:, None, :]) @ bures.T,
    )
    yield "hybrid_mean", replace_mean(base, bures, target_mu + mean - source_mu)
    maps = {
        "bures": bures,
        "cholesky": target_factor @ torch.linalg.inv(reference.posterior_cholesky),
        "scalar": torch.eye(len(source), dtype=source.dtype, device=source.device)
        * (target.trace() / source.trace()).sqrt(),
        "diagonal": diagonal_map(source, target),
    }
    maps["base_ensemble"] = base_aware_map(
        target_factor, empirical_covariance(context_coefficients, regularization=1e-6)
    )
    maps["tr_coscale"] = bures_transport_matrix(
        _posterior_covariance(adapter, variance_scale=1.0, truncation_scale=1.0),
        _posterior_covariance(
            adapter, variance_scale=fit.gate_scale, truncation_scale=fit.gate_scale
        ),
    )
    for name, matrix in maps.items():
        yield name, spread_transport(base, matrix)
