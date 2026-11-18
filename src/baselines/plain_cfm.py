"""Direct conditional flow-matching baseline."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Mapping

import torch

from morf import GaussianReference, PosteriorSamples
from morf._config import restore_config
from morf._vendor.torchcfm import ConditionalFlowMatcher
from morf.integrators import integrate_flow
from morf.networks import AdaLNMLP


@dataclass(frozen=True)
class PlainCFMConfig:
    """Training and posterior-sampling settings for direct conditional CFM."""

    width: int = 128
    depth: int = 4
    epochs: int = 2000
    patience: int = 200
    batch: int = 256
    learning_rate: float = 5e-4
    n_samples: int = 256
    n_steps: int = 100
    chunk: int = 8
    seed: int = 0
    condition: Literal["y", "mu"] = "y"
    normalize_condition: bool = False
    weight_decay: float = 0.0
    gradient_clip: float = 0.0

    def __post_init__(self) -> None:
        positive_counts = (
            "width",
            "depth",
            "epochs",
            "patience",
            "batch",
            "n_samples",
            "n_steps",
            "chunk",
        )
        for name in positive_counts:
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.condition not in {"y", "mu"}:
            raise ValueError("condition must be 'y' or 'mu'")
        for name in ("learning_rate", "weight_decay", "gradient_clip"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value < 0 or (name == "learning_rate" and value == 0):
                raise ValueError(f"{name} has an invalid value")


class PlainCFM:
    r"""Learn modal coefficients with a conditional flow.

    Standard-normal vectors are transported to coefficients of shape
    ``(batch, n_modes)``. Conditions are sensor observations ``y`` or
    the analytic Gaussian posterior mean ``mu``.
    """

    def __init__(
        self,
        reference: GaussianReference,
        config: PlainCFMConfig | Mapping[str, object] | None = None,
        *,
        device: str | torch.device | None = None,
    ) -> None:
        if config is None:
            config = PlainCFMConfig()
        elif not isinstance(config, PlainCFMConfig):
            config = PlainCFMConfig(**config)
        self.config = config
        self.reference = reference.to(device=device or reference.device)
        self.network: AdaLNMLP | None = None
        self.condition_mean: torch.Tensor | None = None
        self.condition_std: torch.Tensor | None = None
        self.best_validation_loss = float("inf")
        self.history: dict[str, list] = {"epoch": [], "train": [], "validation": []}

    @property
    def device(self) -> torch.device:
        """Device shared by the Gaussian reference and conditional flow."""

        return self.reference.device

    def _raw_condition(self, observations: torch.Tensor) -> torch.Tensor:
        """Select sparse observations or the analytic posterior mean as context."""

        if self.config.condition == "y":
            return observations
        return self.reference.posterior_mean(observations)

    def _condition(self, observations: torch.Tensor) -> torch.Tensor:
        """Construct the optionally standardized network condition."""

        condition = self._raw_condition(observations).float()
        if self.config.normalize_condition:
            if self.condition_mean is None or self.condition_std is None:
                raise RuntimeError("condition statistics are unavailable")
            condition = (condition - self.condition_mean) / self.condition_std
        return condition

    def _validate(
        self,
        observations: torch.Tensor,
        coefficients: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Move a paired batch to the model device and validate its shapes."""

        observations, _ = self.reference._observations(observations)
        coefficients = torch.as_tensor(
            coefficients,
            dtype=self.reference.dtype,
            device=self.device,
        )
        if coefficients.shape != (len(observations), self.reference.dimension):
            raise ValueError("coefficients have the wrong shape")
        return observations, coefficients

    def fit(
        self,
        train_observations: torch.Tensor,
        train_coefficients: torch.Tensor,
        validation_observations: torch.Tensor,
        validation_coefficients: torch.Tensor,
        *,
        evaluation_seed: int = 0,
        verbose: bool = True,
    ) -> "PlainCFM":
        r"""Fit the conditional flow with fixed validation randomness.

        Observations have shape ``(batch, n_observations)`` and coefficients
        have shape ``(batch, n_modes)``. Training uses one seeded random stream.
        Validation noise, initial states, and the time grid are fixed.
        """

        train_observations, train_coefficients = self._validate(
            train_observations,
            train_coefficients,
        )
        validation_observations, validation_coefficients = self._validate(
            validation_observations,
            validation_coefficients,
        )
        stats_generator = torch.Generator(device=self.device)
        stats_generator.manual_seed(self.config.seed + 909)
        noisy_train = self.reference.add_observation_noise(
            train_observations,
            generator=stats_generator,
        )
        raw_train_condition = self._raw_condition(noisy_train).float()
        condition_dimension = int(raw_train_condition.shape[1])
        if self.config.normalize_condition:
            self.condition_mean = raw_train_condition.mean(0)
            self.condition_std = raw_train_condition.std(0).clamp_min(0.001)
        else:
            self.condition_mean = torch.zeros(condition_dimension, device=self.device)
            self.condition_std = torch.ones(condition_dimension, device=self.device)
        self.network = AdaLNMLP(
            dimension=self.reference.dimension,
            condition_dimension=condition_dimension,
            width=self.config.width,
            depth=self.config.depth,
        ).to(self.device)
        matcher = ConditionalFlowMatcher(sigma=0.0)
        optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            factor=0.5,
            patience=60,
            min_lr=1e-5,
        )
        train_generator = torch.Generator(device=self.device)
        train_generator.manual_seed(self.config.seed + 1)
        validation_generator = torch.Generator(device=self.device)
        validation_generator.manual_seed(int(evaluation_seed))
        noisy_validation = self.reference.add_observation_noise(
            validation_observations,
            generator=validation_generator,
        )
        validation_condition = self._condition(noisy_validation)
        validation_target = validation_coefficients.float()
        base_generator = torch.Generator(device=self.device)
        base_generator.manual_seed(int(evaluation_seed) + 31)
        validation_base = torch.randn(
            validation_target.shape,
            generator=base_generator,
            device=self.device,
        )
        time_grid = torch.linspace(0.02, 0.98, 16, device=self.device)

        def validation_loss() -> float:
            assert self.network is not None
            self.network.eval()
            loss_sum = 0.0
            with torch.no_grad():
                for time_value in time_grid:
                    flow_times = torch.full(
                        (len(validation_target),),
                        float(time_value),
                        device=self.device,
                    )
                    interpolated_coefficients = (
                        time_value * validation_target
                        + (1 - time_value) * validation_base
                    )
                    target_velocity = validation_target - validation_base
                    predicted_velocity = self.network(
                        flow_times,
                        interpolated_coefficients,
                        validation_condition,
                    )
                    loss_sum += (
                        (predicted_velocity - target_velocity)
                        .square()
                        .mean()
                        .item()
                    )
            return loss_sum / len(time_grid)

        best_state = None
        bad_epochs = 0
        started = time.time()
        for epoch in range(self.config.epochs):
            self.network.train()
            permutation = torch.randperm(
                len(train_observations),
                device=self.device,
                generator=train_generator,
            )
            training_loss_sum = 0.0
            for start in range(0, len(permutation), self.config.batch):
                indices = permutation[start : start + self.config.batch]
                noisy_observations = self.reference.add_observation_noise(
                    train_observations[indices],
                    generator=train_generator,
                )
                condition = self._condition(noisy_observations)
                target_coefficients = train_coefficients[indices].float()
                base_coefficients = torch.randn(
                    len(indices),
                    self.reference.dimension,
                    generator=train_generator,
                    device=self.device,
                )
                flow_times = torch.rand(
                    len(indices),
                    generator=train_generator,
                    device=self.device,
                )
                (
                    flow_times,
                    interpolated_coefficients,
                    target_velocity,
                ) = matcher.sample_location_and_conditional_flow(
                    base_coefficients,
                    target_coefficients,
                    t=flow_times,
                )
                predicted_velocity = self.network(
                    flow_times,
                    interpolated_coefficients,
                    condition,
                )
                loss = (predicted_velocity - target_velocity).square().mean()
                optimizer.zero_grad()
                loss.backward()
                if self.config.gradient_clip:
                    torch.nn.utils.clip_grad_norm_(
                        self.network.parameters(),
                        self.config.gradient_clip,
                    )
                optimizer.step()
                training_loss_sum += loss.item() * len(indices)
            train_loss = training_loss_sum / len(train_observations)
            validation_score = validation_loss()
            if not math.isfinite(validation_score):
                raise RuntimeError("validation loss became non-finite")
            scheduler.step(validation_score)
            if epoch % 10 == 0 or epoch == self.config.epochs - 1:
                self.history["epoch"].append(epoch)
                self.history["train"].append(train_loss)
                self.history["validation"].append(validation_score)
            if validation_score < self.best_validation_loss - 1e-6:
                self.best_validation_loss = validation_score
                bad_epochs = 0
                best_state = copy.deepcopy(self.network.state_dict())
            else:
                bad_epochs += 1
            if verbose and (epoch % 50 == 0 or epoch == self.config.epochs - 1):
                print(
                    f"epoch={epoch:4d} train={train_loss:.4e} "
                    f"val={validation_score:.4e} "
                    f"best={self.best_validation_loss:.4e}"
                )
            if bad_epochs >= self.config.patience:
                break
        if best_state is None:
            raise RuntimeError("training did not produce a finite model state")
        self.network.load_state_dict(best_state)
        self.network.eval()
        if verbose:
            print(f"training completed in {time.time() - started:.1f} seconds")
        return self

    @torch.no_grad()
    def sample_posterior(
        self,
        observations: torch.Tensor,
        *,
        n_samples: int | None = None,
        n_steps: int | None = None,
        chunk: int | None = None,
        seed: int | None = None,
        sample_key: str = "",
    ) -> PosteriorSamples:
        """Integrate conditional flows and return modal posterior samples.

        ``sample_key`` deterministically separates random streams for experiment
        domains without altering the configured base seed.  Sampling proceeds
        in observation batches but draws from one continuous generator stream.
        """

        if self.network is None:
            raise RuntimeError("the model must be fitted or loaded first")
        observations, _ = self.reference._observations(observations)
        condition = self._condition(observations)
        sample_count = self.config.n_samples if n_samples is None else int(n_samples)
        step_count = self.config.n_steps if n_steps is None else int(n_steps)
        chunk_size = self.config.chunk if chunk is None else int(chunk)
        generator = torch.Generator(device=self.device)
        base_seed = self.config.seed + 12_345 if seed is None else int(seed)
        key_offset = sum(ord(character) for character in sample_key)
        generator.manual_seed(base_seed + key_offset)
        posterior_coefficients = torch.empty(
            len(observations),
            sample_count,
            self.reference.dimension,
            device=self.device,
        )
        self.network.eval()
        for start in range(0, len(observations), chunk_size):
            batch_condition = condition[start : start + chunk_size]
            batch_size = len(batch_condition)
            repeated_condition = batch_condition.repeat_interleave(
                sample_count,
                dim=0,
            )
            base_coefficients = torch.randn(
                batch_size * sample_count,
                self.reference.dimension,
                generator=generator,
                device=self.device,
            )

            sampled_coefficients = integrate_flow(
                lambda time, state: self.network(time, state, repeated_condition),
                base_coefficients,
                n_steps=step_count,
                integrator="heun",
            )
            posterior_coefficients[
                start : start + batch_size
            ] = sampled_coefficients.reshape(
                batch_size,
                sample_count,
                self.reference.dimension,
            )
        return PosteriorSamples(posterior_coefficients.double().contiguous())

    def save(self, path: str | Path, *, coefficient_transform: str = "pod") -> None:
        """Save flow weights, condition statistics, and model settings."""

        if self.network is None or self.condition_mean is None or self.condition_std is None:
            raise RuntimeError("cannot save an unfitted model")
        checkpoint = {
            "state_dict": self.network.state_dict(),
            "d": self.reference.dimension,
            "config": asdict(self.config),
            "best_val": self.best_validation_loss,
            "coeff_transform": coefficient_transform,
            "cond_mean": self.condition_mean.detach().cpu(),
            "cond_std": self.condition_std.detach().cpu(),
        }
        torch.save(checkpoint, Path(path))

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        reference: GaussianReference,
        device: str | torch.device | None = None,
        config: PlainCFMConfig | Mapping[str, object] | None = None,
        coefficient_transform: str = "pod",
    ) -> "PlainCFM":
        """Load flow weights, condition statistics, and model settings."""

        target_device = torch.device(device or reference.device)
        checkpoint = torch.load(Path(path), map_location=target_device, weights_only=True)
        if checkpoint["coeff_transform"] != coefficient_transform:
            raise ValueError("checkpoint coefficient transform differs from the caller")
        if int(checkpoint["d"]) != reference.dimension:
            raise ValueError("checkpoint modal dimension differs from the reference")
        typed = restore_config(PlainCFMConfig, checkpoint["config"], config)
        model = cls(reference, typed, device=target_device)
        model.condition_mean = checkpoint["cond_mean"].to(target_device).float()
        model.condition_std = checkpoint["cond_std"].to(target_device).float()
        model.best_validation_loss = float(checkpoint["best_val"])
        model.network = AdaLNMLP(
            dimension=reference.dimension,
            condition_dimension=int(model.condition_mean.numel()),
            width=typed.width,
            depth=typed.depth,
        ).to(target_device)
        model.network.load_state_dict(checkpoint["state_dict"])
        model.network.eval()
        return model
