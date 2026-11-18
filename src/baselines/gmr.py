"""Gaussian-mixture regression baseline in residual coordinates."""

from __future__ import annotations

import math
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

import torch

from morf import GaussianReference, PosteriorSamples
from morf._config import restore_config

_LOG_2PI = math.log(2.0 * math.pi)
_BIC_COMPONENTS = (1, 2, 3, 4, 6, 8, 10, 12, 16, 20)


def _multivariate_log_density(
    values: torch.Tensor,
    means: torch.Tensor,
    covariances: torch.Tensor,
) -> torch.Tensor:
    """Evaluate full-covariance Gaussian log densities for all components.

    ``values`` has shape ``(batch, dimensions)``, ``means`` has shape
    ``(components, dimensions)``, and ``covariances`` has shape
    ``(components, dimensions, dimensions)``.  The result has shape
    ``(batch, components)``.
    """

    dimension = values.shape[-1]
    identity = torch.eye(dimension, device=values.device, dtype=values.dtype)
    cholesky = torch.linalg.cholesky(covariances + 1e-9 * identity)
    log_determinant = 2.0 * torch.log(torch.diagonal(cholesky, dim1=-2, dim2=-1)).sum(-1)
    difference = values[..., None, :] - means
    normalized = torch.linalg.solve_triangular(
        cholesky,
        difference.unsqueeze(-1),
        upper=False,
    ).squeeze(-1)
    mahalanobis = normalized.square().sum(-1)
    return -0.5 * (dimension * _LOG_2PI + log_determinant + mahalanobis)


@dataclass(frozen=True)
class GMRConfig:
    """Fitting and sampling settings for Gaussian-mixture regression."""

    residual_dimensions: int = 64
    max_components: int = 20
    covariance_type: str = "full"
    covariance_regularization: float = 1e-6
    mixture_seed: int = 0
    n_samples: int = 256
    seed: int = 0

    def __post_init__(self) -> None:
        if self.residual_dimensions <= 0 or self.max_components <= 0 or self.n_samples <= 0:
            raise ValueError("dimensions, components, and samples must be positive")
        if self.covariance_type != "full":
            raise ValueError("only full mixture covariance is supported")
        if self.covariance_regularization <= 0:
            raise ValueError("covariance_regularization must be positive")


class GaussianMixtureResidualBaseline:
    """Regress selected whitened residual modes with a Gaussian mixture.

    Fitting forms a joint vector from the observation residual and the
    highest-variance modal residual coordinates.  At sampling time, standard
    Gaussian-mixture conditioning supplies those selected coordinates; all
    remaining coordinates are drawn from their fitted marginal normals.
    Returned coefficients have shape ``(batch, n_samples, n_modes)``.
    """

    def __init__(
        self,
        reference: GaussianReference,
        config: GMRConfig | Mapping[str, object] | None = None,
        *,
        device: str | torch.device | None = None,
    ) -> None:
        if config is None:
            config = GMRConfig()
        elif not isinstance(config, GMRConfig):
            config = GMRConfig(**config)
        if config.residual_dimensions > reference.dimension:
            raise ValueError("residual_dimensions exceeds the modal dimension")
        self.config = config
        self.reference = reference.to(device=device or reference.device)
        self.selected_dimensions: torch.Tensor | None = None
        self.residual_mean: torch.Tensor | None = None
        self.residual_std: torch.Tensor | None = None
        self.joint_mean: torch.Tensor | None = None
        self.joint_std: torch.Tensor | None = None
        self.log_weights: torch.Tensor | None = None
        self.mixture_means: torch.Tensor | None = None
        self.mixture_covariances: torch.Tensor | None = None
        self.selected_components: int | None = None
        self.average_log_likelihood: float | None = None
        self.candidate_audits: list[dict] = []
        self.selected_candidate_audit: dict | None = None

    @property
    def device(self) -> torch.device:
        """Device holding the reference posterior and fitted mixture tensors."""

        return self.reference.device

    def _pairs(
        self,
        observations: torch.Tensor,
        coefficients: torch.Tensor,
        seed: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return observation and modal residuals under one noise realization."""

        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)
        noisy = self.reference.add_observation_noise(observations, generator=generator)
        observation_residual = self.reference.observation_residual(noisy)
        gaussian_mean = self.reference.posterior_mean(noisy)
        residual = self.reference.whiten(coefficients, gaussian_mean)
        return observation_residual, residual

    def fit(
        self,
        train_observations: torch.Tensor,
        train_coefficients: torch.Tensor,
        *,
        verbose: bool = True,
    ) -> "GaussianMixtureResidualBaseline":
        """Fit a BIC-selected full-covariance mixture in joint residual space."""

        train_observations, _ = self.reference._observations(train_observations)
        train_coefficients = torch.as_tensor(
            train_coefficients,
            dtype=self.reference.dtype,
            device=self.device,
        )
        if train_coefficients.shape != (len(train_observations), self.reference.dimension):
            raise ValueError("train_coefficients have the wrong shape")
        observation_residual, residual = self._pairs(
            train_observations,
            train_coefficients,
            self.config.seed + 1,
        )
        variance = residual.var(0)
        self.residual_mean = residual.mean(0)
        self.residual_std = residual.std(0).clamp_min(1e-6)
        self.selected_dimensions = (
            torch.argsort(variance, descending=True)[: self.config.residual_dimensions]
            .sort()
            .values
        )
        reduced = residual[:, self.selected_dimensions]
        joint = torch.cat([observation_residual, reduced], dim=1)
        self.joint_mean = joint.mean(0)
        self.joint_std = joint.std(0).clamp_min(1e-6)
        standardized = ((joint - self.joint_mean) / self.joint_std).double().cpu().numpy()
        from sklearn.mixture import GaussianMixture

        best = None
        self.candidate_audits = []
        self.selected_candidate_audit = None
        for components in _BIC_COMPONENTS:
            if components > self.config.max_components:
                continue
            mixture = GaussianMixture(
                n_components=components,
                covariance_type="full",
                reg_covar=self.config.covariance_regularization,
                random_state=self.config.mixture_seed,
                max_iter=300,
                n_init=1,
            ).fit(standardized)
            bic = float(mixture.bic(standardized))
            candidate = {
                "components": components,
                "converged": bool(mixture.converged_),
                "n_iter": int(mixture.n_iter_),
                "lower_bound": float(mixture.lower_bound_),
                "bic": bic,
                "warnings": [],
            }
            if not candidate["converged"]:
                message = (
                    f"GMR candidate K={components} did not converge after {mixture.n_iter_} "
                    "iterations and remains eligible for BIC selection."
                )
                candidate["warnings"].append(message)
                warnings.warn(message, RuntimeWarning, stacklevel=2)
            self.candidate_audits.append(candidate)
            if best is None or bic < best[1]:
                best = components, bic, mixture
        if best is None:
            raise RuntimeError("no valid mixture component count")
        self.selected_components, _, mixture = best
        self.selected_candidate_audit = dict(next(
            candidate for candidate in self.candidate_audits
            if candidate["components"] == self.selected_components
        ))
        self.log_weights = torch.log(
            torch.as_tensor(
                mixture.weights_,
                device=self.device,
                dtype=torch.float64,
            )
        )
        self.mixture_means = torch.as_tensor(
            mixture.means_,
            device=self.device,
            dtype=torch.float64,
        )
        self.mixture_covariances = torch.as_tensor(
            mixture.covariances_,
            device=self.device,
            dtype=torch.float64,
        )
        self.average_log_likelihood = float(mixture.score(standardized))
        if verbose:
            print(
                f"GMR selected {self.selected_components} components over "
                f"{self.config.residual_dimensions} residual modes"
            )
        return self

    @property
    def n_observations(self) -> int:
        """Conditioning dimension encoded in the fitted joint mixture.

        This equals the number of scalar observation residuals. Access before
        fitting or loading a mixture raises ``RuntimeError``.
        """

        if self.mixture_means is None:
            raise RuntimeError("the mixture has not been fitted or loaded")
        return int(self.mixture_means.shape[1] - self.config.residual_dimensions)

    def _conditional_blocks(
        self,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Precompute mixture blocks for residuals conditioned on context."""

        assert self.mixture_means is not None and self.mixture_covariances is not None
        n_observations = self.n_observations
        mean_context = self.mixture_means[:, :n_observations]
        mean_residual = self.mixture_means[:, n_observations:]
        covariance_context = self.mixture_covariances[
            :, :n_observations, :n_observations
        ]
        covariance_cross = self.mixture_covariances[
            :, :n_observations, n_observations:
        ]
        covariance_reverse = self.mixture_covariances[
            :, n_observations:, :n_observations
        ]
        covariance_residual = self.mixture_covariances[
            :, n_observations:, n_observations:
        ]
        identity = torch.eye(
            n_observations,
            device=self.device,
            dtype=torch.float64,
        )
        regression = covariance_reverse @ torch.linalg.inv(covariance_context + 1e-9 * identity)
        conditional_covariance = covariance_residual - regression @ covariance_cross
        residual_identity = torch.eye(
            self.config.residual_dimensions,
            device=self.device,
            dtype=torch.float64,
        )
        conditional_covariance = (
            0.5
            * (conditional_covariance + conditional_covariance.transpose(-1, -2))
            + 1e-9 * residual_identity
        )
        conditional_cholesky = torch.linalg.cholesky(conditional_covariance)
        return (
            mean_context,
            mean_residual,
            covariance_context,
            regression,
            conditional_cholesky,
        )

    @torch.no_grad()
    def sample_posterior(
        self,
        observations: torch.Tensor,
        *,
        n_samples: int | None = None,
        seed: int | None = None,
        sample_key: str = "",
    ) -> PosteriorSamples:
        r"""Draw conditional mixture samples and restore modal coefficients.

        ``sample_key`` sets a deterministic stream for each domain. Draws
        proceed through component assignments, selected-mode noise, and
        full-dimensional residual noise.
        """

        required = (
            self.selected_dimensions,
            self.residual_mean,
            self.residual_std,
            self.joint_mean,
            self.joint_std,
            self.log_weights,
            self.mixture_means,
            self.mixture_covariances,
        )
        if any(value is None for value in required):
            raise RuntimeError("the mixture must be fitted or loaded first")
        observations, _ = self.reference._observations(observations)
        observation_residual = self.reference.observation_residual(observations)
        gaussian_mean = self.reference.posterior_mean(observations)
        n_observations = self.n_observations
        standardized = (
            observation_residual - self.joint_mean[:n_observations]
        ) / self.joint_std[:n_observations]
        (
            mean_context,
            mean_residual,
            covariance_context,
            regression,
            cholesky,
        ) = self._conditional_blocks()
        log_responsibility = self.log_weights[None] + _multivariate_log_density(
            standardized,
            mean_context,
            covariance_context,
        )
        responsibility = torch.softmax(log_responsibility, dim=1)
        difference = standardized[:, None, :] - mean_context[None]
        conditional_mean = mean_residual[None] + torch.einsum(
            "kqm,ekm->ekq",
            regression,
            difference,
        )
        samples = self.config.n_samples if n_samples is None else int(n_samples)
        generator = torch.Generator(device=self.device)
        base_seed = self.config.seed + 23_456 if seed is None else int(seed)
        key_offset = sum(ord(character) for character in sample_key)
        generator.manual_seed(base_seed + key_offset)
        assignments = torch.multinomial(
            responsibility,
            samples,
            replacement=True,
            generator=generator,
        )
        batch_indices = torch.arange(len(observations), device=self.device)[:, None]
        selected_mean = conditional_mean[batch_indices, assignments]
        selected_coordinate_noise = torch.randn(
            len(observations),
            samples,
            self.config.residual_dimensions,
            generator=generator,
            device=self.device,
            dtype=torch.float64,
        )
        reduced_standardized = selected_mean.clone()
        for component in range(responsibility.shape[1]):
            mask = assignments == component
            if mask.any():
                reduced_standardized[mask] += (
                    selected_coordinate_noise[mask] @ cholesky[component].T
                )
        reduced = (
            reduced_standardized * self.joint_std[n_observations:]
            + self.joint_mean[n_observations:]
        )
        full_residual_noise = torch.randn(
            len(observations),
            samples,
            self.reference.dimension,
            generator=generator,
            device=self.device,
            dtype=torch.float64,
        )
        residual = self.residual_mean + self.residual_std * full_residual_noise
        residual[:, :, self.selected_dimensions] = reduced
        coefficients = gaussian_mean[:, None, :] + self.reference.color(residual)
        return PosteriorSamples(coefficients.contiguous())

    def _state(self) -> dict:
        """Return the mixture checkpoint dictionary."""

        required = (
            self.selected_dimensions,
            self.joint_mean,
            self.joint_std,
            self.residual_mean,
            self.residual_std,
            self.log_weights,
            self.mixture_means,
            self.mixture_covariances,
        )
        if any(value is None for value in required):
            raise RuntimeError("cannot save an unfitted mixture")
        return {
            "eps_idx": self.selected_dimensions.cpu(),
            "z_mean": self.joint_mean.cpu(),
            "z_std": self.joint_std.cpu(),
            "eps_mean_full": self.residual_mean.cpu(),
            "eps_std_full": self.residual_std.cpu(),
            "log_w": self.log_weights.cpu(),
            "means": self.mixture_means.cpu(),
            "covs": self.mixture_covariances.cpu(),
            "ksel": self.selected_components,
            "avg_ll": self.average_log_likelihood,
            "config": asdict(self.config),
            "candidate_audits": self.candidate_audits,
            "selected_candidate_audit": self.selected_candidate_audit,
        }

    def save(self, path: str | Path) -> None:
        """Save fitted mixture statistics without serializing sklearn objects."""

        torch.save(self._state(), Path(path))

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        reference: GaussianReference,
        device: str | torch.device | None = None,
        config: GMRConfig | Mapping[str, object] | None = None,
    ) -> "GaussianMixtureResidualBaseline":
        """Load mixture parameters and tensors from a checkpoint."""

        target_device = torch.device(device or reference.device)
        checkpoint = torch.load(Path(path), map_location=target_device, weights_only=True)
        typed = restore_config(GMRConfig, checkpoint["config"], config)
        model = cls(reference, typed, device=target_device)
        model.selected_dimensions = checkpoint["eps_idx"].to(target_device)
        model.joint_mean = checkpoint["z_mean"].to(target_device)
        model.joint_std = checkpoint["z_std"].to(target_device)
        model.residual_mean = checkpoint["eps_mean_full"].to(target_device)
        model.residual_std = checkpoint["eps_std_full"].to(target_device)
        model.log_weights = checkpoint["log_w"].to(target_device)
        model.mixture_means = checkpoint["means"].to(target_device)
        model.mixture_covariances = checkpoint["covs"].to(target_device)
        model.selected_components = checkpoint["ksel"]
        model.average_log_likelihood = checkpoint["avg_ll"]
        model.candidate_audits = checkpoint["candidate_audits"]
        model.selected_candidate_audit = checkpoint["selected_candidate_audit"]
        return model
