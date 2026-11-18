"""Deep-ensemble baseline in Gaussian-residual coordinates."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Mapping

import torch
import torch.nn.functional as functional
from torch import nn

from morf import GaussianReference, PosteriorSamples
from morf._config import restore_config


class _GaussianMLP(nn.Module):
    """MLP predicting residual means and variances."""

    def __init__(self, dimension: int, output_dimension: int, width: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dimension, width),
            nn.SELU(),
            nn.Linear(width, width),
            nn.SELU(),
            nn.Linear(width, width),
            nn.SELU(),
            nn.Linear(width, output_dimension),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.net(values)


def _split(
    output: torch.Tensor,
    dimension: int,
    variance_floor: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split ``(..., 2 * n_modes)`` outputs into means and positive variances."""

    mean = output[..., :dimension]
    variance = functional.softplus(output[..., dimension:]) + variance_floor
    return mean, variance


def _gaussian_nll(
    mean: torch.Tensor,
    variance: torch.Tensor,
    target: torch.Tensor,
    beta: float = 0.0,
) -> torch.Tensor:
    r"""Return the mean diagonal-Gaussian negative log likelihood.

    ``mean``, ``variance``, and ``target`` have shape ``(batch, n_modes)``.
    ``beta`` controls variance weighting of each loss term.
    """

    loss = 0.5 * ((target - mean).square() / variance + torch.log(variance))
    if beta > 0:
        loss = loss * variance.detach().pow(beta)
    return loss.mean()


@dataclass(frozen=True)
class EnsembleConfig:
    """Training and posterior-sampling settings for the residual ensemble."""

    n_members: int = 10
    width: int = 64
    epochs: int = 3000
    patience: int = 250
    batch: int = 512
    learning_rate: float = 1e-3
    variance_floor: float = 1e-4
    beta_nll: float = 0.5
    mse_warmup: int = 0
    n_samples: int = 256
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("n_members", "width", "epochs", "patience", "batch", "n_samples"):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.learning_rate <= 0 or self.variance_floor <= 0:
            raise ValueError("learning_rate and variance_floor must be positive")
        if self.beta_nll < 0 or self.mse_warmup < 0:
            raise ValueError("beta_nll and mse_warmup must be nonnegative")


class DeepEnsembleBaseline:
    r"""Predict a mixture of diagonal-Gaussian residual distributions.

    Each member maps the Gaussian posterior mean to residual means and
    variances. Samples are transformed back to modal coefficients.
    ``sampling="iid"`` returns exactly ``n_samples`` draws with uniformly
    selected members. ``sampling="balanced"`` allocates equal sample blocks
    to members, with at least two draws per member.
    """

    def __init__(
        self,
        reference: GaussianReference,
        config: EnsembleConfig | Mapping[str, object] | None = None,
        *,
        device: str | torch.device | None = None,
    ) -> None:
        if config is None:
            config = EnsembleConfig()
        elif not isinstance(config, EnsembleConfig):
            config = EnsembleConfig(**config)
        self.config = config
        self.reference = reference.to(device=device or reference.device)
        self.members: list[_GaussianMLP] = []
        self.condition_mean: torch.Tensor | None = None
        self.condition_std: torch.Tensor | None = None
        self.best_validation_loss = float("inf")
        self.history: dict[str, list] = {"epoch": [], "train": [], "validation": []}
        self.member_histories: list[dict] = []

    @property
    def device(self) -> torch.device:
        """Device shared by the Gaussian reference and ensemble members."""

        return self.reference.device

    def _condition(self, gaussian_mean: torch.Tensor) -> torch.Tensor:
        if self.condition_mean is None or self.condition_std is None:
            raise RuntimeError("condition statistics are unavailable")
        return (gaussian_mean.float() - self.condition_mean) / self.condition_std

    def _pairs(
        self,
        observations: torch.Tensor,
        coefficients: torch.Tensor,
        *,
        seed: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build posterior-mean/residual pairs using one fixed noise stream."""

        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)
        noisy_observations = self.reference.add_observation_noise(
            observations,
            generator=generator,
        )
        posterior_mean = self.reference.posterior_mean(noisy_observations)
        residual = self.reference.whiten(coefficients, posterior_mean).float()
        return posterior_mean, residual

    def _train_member(
        self,
        member_index: int,
        train_observations: torch.Tensor,
        train_coefficients: torch.Tensor,
        validation_observations: torch.Tensor,
        validation_coefficients: torch.Tensor,
        evaluation_seed: int,
        verbose: bool,
    ) -> tuple[_GaussianMLP, float, dict[str, list]]:
        """Train one independently seeded residual-density network."""

        member_seed = self.config.seed + 1000 * member_index
        torch.manual_seed(member_seed)
        network = _GaussianMLP(
            self.reference.dimension,
            2 * self.reference.dimension,
            self.config.width,
        ).to(self.device)
        optimizer = torch.optim.Adam(network.parameters(), lr=self.config.learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            factor=0.5,
            patience=60,
            min_lr=1e-5,
        )
        train_generator = torch.Generator(device=self.device)
        train_generator.manual_seed(member_seed + 1)
        validation_mean, validation_residual = self._pairs(
            validation_observations,
            validation_coefficients,
            seed=evaluation_seed,
        )
        validation_condition = self._condition(validation_mean)
        history: dict[str, list] = {
            "epoch": [], "train": [], "validation": [],
            "validation_nll": [], "validation_mse": [],
        }
        best_state = None
        best_nll = float("inf")
        best_epoch = None
        bad_epochs = 0
        for epoch in range(self.config.epochs):
            network.train()
            permutation = torch.randperm(
                len(train_observations),
                device=self.device,
                generator=train_generator,
            )
            total_mse = 0.0
            for start in range(0, len(permutation), self.config.batch):
                indices = permutation[start : start + self.config.batch]
                noisy_observations = self.reference.add_observation_noise(
                    train_observations[indices],
                    generator=train_generator,
                )
                gaussian_mean = self.reference.posterior_mean(noisy_observations)
                residual = self.reference.whiten(
                    train_coefficients[indices],
                    gaussian_mean,
                ).float()
                prediction = network(self._condition(gaussian_mean))
                prediction_mean, prediction_variance = _split(
                    prediction,
                    self.reference.dimension,
                    self.config.variance_floor,
                )
                mse = (prediction_mean - residual).square().mean()
                loss = (
                    mse
                    if epoch < self.config.mse_warmup
                    else _gaussian_nll(
                        prediction_mean,
                        prediction_variance,
                        residual,
                        self.config.beta_nll,
                    )
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                total_mse += mse.item() * len(indices)
            network.eval()
            with torch.no_grad():
                validation_prediction = network(validation_condition)
                prediction_mean, prediction_variance = _split(
                    validation_prediction,
                    self.reference.dimension,
                    self.config.variance_floor,
                )
                validation_nll = float(
                    _gaussian_nll(
                        prediction_mean,
                        prediction_variance,
                        validation_residual,
                    )
                )
                validation_mse = float((prediction_mean - validation_residual).square().mean())
            scheduler.step(validation_nll)
            history["epoch"].append(epoch)
            history["train"].append(total_mse / len(train_observations))
            history["validation"].append(validation_mse)
            history["validation_mse"].append(validation_mse)
            history["validation_nll"].append(validation_nll)
            if validation_nll < best_nll - 1e-6:
                best_nll = validation_nll
                best_epoch = epoch
                bad_epochs = 0
                best_state = {
                    key: value.detach().clone()
                    for key, value in network.state_dict().items()
                }
            else:
                bad_epochs += 1
            if verbose and (epoch % 50 == 0 or epoch == self.config.epochs - 1):
                print(
                    f"member={member_index + 1} epoch={epoch:4d} "
                    f"val_nll={validation_nll:+.4e}"
                )
            if bad_epochs >= self.config.patience:
                break
        if best_state is None:
            raise RuntimeError("ensemble member did not produce a finite state")
        network.load_state_dict(best_state)
        network.eval()
        self.member_histories.append({
            "member_index": member_index,
            "early_stopping_metric": "validation_nll",
            "best_validation_nll": best_nll,
            "best_epoch": best_epoch,
            "stopped_epoch": epoch,
            "epochs_completed": epoch + 1,
            "stopped_early": epoch + 1 < self.config.epochs and bad_epochs >= self.config.patience,
            "history": history,
        })
        return network, best_nll, history

    def fit(
        self,
        train_observations: torch.Tensor,
        train_coefficients: torch.Tensor,
        validation_observations: torch.Tensor,
        validation_coefficients: torch.Tensor,
        *,
        evaluation_seed: int = 0,
        verbose: bool = True,
    ) -> "DeepEnsembleBaseline":
        """Fit all ensemble members on observations and modal coefficients.

        Observation tensors have shape ``(batch, n_observations)`` and
        coefficient tensors have shape ``(batch, n_modes)``.  Validation noise
        is held fixed across members through ``evaluation_seed``.
        """

        train_observations, _ = self.reference._observations(train_observations)
        validation_observations, _ = self.reference._observations(validation_observations)
        train_coefficients = torch.as_tensor(
            train_coefficients,
            dtype=self.reference.dtype,
            device=self.device,
        )
        validation_coefficients = torch.as_tensor(
            validation_coefficients,
            dtype=self.reference.dtype,
            device=self.device,
        )
        expected_train_shape = (len(train_observations), self.reference.dimension)
        expected_validation_shape = (
            len(validation_observations),
            self.reference.dimension,
        )
        if (
            train_coefficients.shape != expected_train_shape
            or validation_coefficients.shape != expected_validation_shape
        ):
            raise ValueError("coefficient tensors have the wrong shape")
        condition_generator = torch.Generator(device=self.device)
        condition_generator.manual_seed(self.config.seed + 909)
        noisy_observations = self.reference.add_observation_noise(
            train_observations,
            generator=condition_generator,
        )
        posterior_means = self.reference.posterior_mean(noisy_observations).float()
        self.condition_mean = posterior_means.mean(0)
        self.condition_std = posterior_means.std(0).clamp_min(0.001)
        started = time.time()
        member_losses = []
        self.members = []
        self.member_histories = []
        for member_index in range(self.config.n_members):
            network, loss, history = self._train_member(
                member_index,
                train_observations,
                train_coefficients,
                validation_observations,
                validation_coefficients,
                evaluation_seed,
                verbose,
            )
            self.members.append(network)
            member_losses.append(loss)
            if member_index == 0:
                self.history = history
        self.best_validation_loss = float(
            sum(member_losses) / len(member_losses)
        )
        if verbose:
            print(f"ensemble training completed in {time.time() - started:.1f} seconds")
        return self

    @torch.no_grad()
    def sample_posterior(
        self,
        observations: torch.Tensor,
        *,
        n_samples: int | None = None,
        seed: int | None = None,
        sampling: str = "balanced",
    ) -> PosteriorSamples:
        r"""Sample the uniformly weighted ensemble posterior.

        ``sampling="iid"`` independently selects a member for each of
        ``n_samples`` draws. ``sampling="balanced"`` assigns equal sample
        blocks to each member and advances one generator across the blocks.
        """

        if not self.members:
            raise RuntimeError("the ensemble must be fitted or loaded first")
        if sampling not in {"balanced", "iid"}:
            raise ValueError("sampling must be 'balanced' or 'iid'")
        observations, _ = self.reference._observations(observations)
        gaussian_mean = self.reference.posterior_mean(observations)
        condition = self._condition(gaussian_mean)
        requested_samples = self.config.n_samples if n_samples is None else int(n_samples)
        if requested_samples < 1:
            raise ValueError("n_samples must be positive")
        samples_per_member = max(2, math.ceil(requested_samples / len(self.members)))
        generator = torch.Generator(device=self.device)
        generator.manual_seed(self.config.seed + 12_345 if seed is None else int(seed))
        if sampling == "iid":
            # Select one uniformly weighted member for each draw.
            parameters = [_split(network(condition), self.reference.dimension,
                                 self.config.variance_floor) for network in self.members]
            means = torch.stack([item[0] for item in parameters], dim=1)
            variances = torch.stack([item[1] for item in parameters], dim=1)
            labels = torch.randint(len(self.members), (len(observations), requested_samples),
                                   generator=generator, device=self.device)
            event = torch.arange(len(observations), device=self.device)[:, None]
            noise = torch.randn(len(observations), requested_samples, self.reference.dimension,
                                generator=generator, device=self.device)
            residual = means[event, labels] + variances[event, labels].sqrt() * noise
            return PosteriorSamples((gaussian_mean[:, None] + self.reference.color(residual)).contiguous())
        coefficient_chunks = []
        for network in self.members:
            prediction = network(condition)
            prediction_mean, prediction_variance = _split(
                prediction,
                self.reference.dimension,
                self.config.variance_floor,
            )
            standard_residual = torch.randn(
                len(observations),
                samples_per_member,
                self.reference.dimension,
                generator=generator,
                device=self.device,
            )
            residual = (
                prediction_mean[:, None, :]
                + prediction_variance.sqrt()[:, None, :] * standard_residual
            )
            coefficients = gaussian_mean[:, None, :] + self.reference.color(residual)
            coefficient_chunks.append(coefficients)
        return PosteriorSamples(torch.cat(coefficient_chunks, dim=1).contiguous())

    def save(self, path: str | Path, *, coefficient_transform: str = "pod") -> None:
        """Save ensemble parameters and member weights."""

        if not self.members or self.condition_mean is None or self.condition_std is None:
            raise RuntimeError("cannot save an unfitted ensemble")
        checkpoint = {
            "members": [member.state_dict() for member in self.members],
            "d": self.reference.dimension,
            "config": asdict(self.config),
            "best_val": self.best_validation_loss,
            "cond_mean": self.condition_mean.detach().cpu(),
            "cond_std": self.condition_std.detach().cpu(),
            "coeff_transform": coefficient_transform,
            "history": self.history,
            "member_histories": self.member_histories,
        }
        torch.save(checkpoint, Path(path))

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        reference: GaussianReference,
        device: str | torch.device | None = None,
        config: EnsembleConfig | Mapping[str, object] | None = None,
        coefficient_transform: str = "pod",
    ) -> "DeepEnsembleBaseline":
        """Load ensemble parameters and member weights."""

        target_device = torch.device(device or reference.device)
        checkpoint = torch.load(Path(path), map_location=target_device, weights_only=True)
        if checkpoint["coeff_transform"] != coefficient_transform:
            raise ValueError("checkpoint coefficient transform differs from the caller")
        if int(checkpoint["d"]) != reference.dimension:
            raise ValueError("checkpoint modal dimension differs from the reference")
        typed = restore_config(EnsembleConfig, checkpoint["config"], config)
        model = cls(reference, typed, device=target_device)
        model.condition_mean = checkpoint["cond_mean"].to(target_device).float()
        model.condition_std = checkpoint["cond_std"].to(target_device).float()
        model.best_validation_loss = float(checkpoint["best_val"])
        model.history = checkpoint["history"]
        model.member_histories = checkpoint["member_histories"]
        for state in checkpoint["members"]:
            network = _GaussianMLP(
                reference.dimension,
                2 * reference.dimension,
                typed.width,
            ).to(target_device)
            network.load_state_dict(state)
            network.eval()
            model.members.append(network)
        return model
