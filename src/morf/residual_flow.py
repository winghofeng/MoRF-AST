"""Modal residual flow matching model."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal, Mapping

import torch

from ._config import restore_config
from ._vendor.torchcfm import ConditionalFlowMatcher
from .gaussian_reference import GaussianReference
from .integrators import integrate_flow
from .networks import AdaLNMLP
from .types import PosteriorSamples


@dataclass(frozen=True)
class MoRFConfig:
    r"""Training and sampling settings for :class:`MoRF`.

    ``condition`` selects observations (``"y"``), the Gaussian posterior
    mean (``"mu"``), or both (``"ymu"``). ``condition_embedding_dimension``
    sets the learned conditioning width.
    """

    width: int = 256
    depth: int = 6
    epochs: int = 2000
    patience: int = 250
    batch: int = 512
    learning_rate: float = 5e-4
    n_samples: int = 256
    n_steps: int = 100
    chunk: int = 8
    seed: int = 0
    condition: Literal["y", "mu", "ymu"] = "mu"
    condition_embedding_dimension: int = 128
    normalize_condition: bool = True
    gradient_clip: float = 1.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.condition_embedding_dimension, bool)
            or not isinstance(self.condition_embedding_dimension, int)
            or self.condition_embedding_dimension <= 0
        ):
            raise ValueError("condition_embedding_dimension must be a positive integer")
        for name in (
            "width",
            "depth",
            "epochs",
            "patience",
            "batch",
            "n_samples",
            "n_steps",
            "chunk",
        ):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be finite and positive")
        if not math.isfinite(self.gradient_clip) or self.gradient_clip < 0:
            raise ValueError("gradient_clip must be finite and nonnegative")
        if self.condition not in {"y", "mu", "ymu"}:
            raise ValueError("condition must be one of 'y', 'mu', or 'ymu'")


class MoRF:
    r"""Modal Residual Flow Matching.

    The flow learns residuals in whitened Gaussian posterior coordinates:

    .. math:: r = L_G^{-1} (c - \mu_G(y)),

    where ``L_G`` is the posterior Cholesky factor. Training and inference
    operate on tensors of observations and modal coefficients.
    """

    def __init__(
        self,
        reference: GaussianReference,
        config: MoRFConfig | Mapping[str, object] | None = None,
        *,
        device: torch.device | str | None = None,
    ) -> None:
        if config is None:
            config = MoRFConfig()
        elif not isinstance(config, MoRFConfig):
            config = MoRFConfig(**config)
        self.config = config
        self.reference = reference.to(device=device or reference.device)
        self.network: AdaLNMLP | None = None
        self.condition_mean: torch.Tensor | None = None
        self.condition_std: torch.Tensor | None = None
        self.condition_dimension: int | None = None
        self.history: dict[str, list[float | int]] = {
            "epoch": [],
            "train": [],
            "validation": [],
        }
        self.best_validation_loss = float("inf")

    @property
    def device(self) -> torch.device:
        return self.reference.device

    @property
    def dimension(self) -> int:
        return self.reference.dimension

    def _validate_pair(
        self, observations: torch.Tensor, coefficients: torch.Tensor, name: str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        observations = torch.as_tensor(
            observations, dtype=self.reference.dtype, device=self.device
        )
        coefficients = torch.as_tensor(
            coefficients, dtype=self.reference.dtype, device=self.device
        )
        if observations.ndim != 2 or observations.shape[1] != self.reference.n_observations:
            raise ValueError(
                f"{name}_observations must have shape (batch, "
                f"{self.reference.n_observations})"
            )
        if coefficients.ndim != 2 or coefficients.shape != (
            len(observations),
            self.dimension,
        ):
            raise ValueError(
                f"{name}_coefficients must have shape "
                f"({len(observations)}, {self.dimension})"
            )
        if len(observations) == 0:
            raise ValueError(f"{name} tensors must not be empty")
        if not torch.isfinite(observations).all() or not torch.isfinite(
            coefficients
        ).all():
            raise ValueError(f"{name} tensors must be finite")
        return observations, coefficients

    def _raw_condition(
        self, observations: torch.Tensor, gaussian_mean: torch.Tensor
    ) -> torch.Tensor:
        if self.config.condition == "y":
            return observations
        if self.config.condition == "mu":
            return gaussian_mean
        return torch.cat([observations.to(gaussian_mean.dtype), gaussian_mean], dim=-1)

    def _normalized_condition(self, condition: torch.Tensor) -> torch.Tensor:
        condition = condition.float()
        if not self.config.normalize_condition:
            return condition
        if self.condition_mean is None or self.condition_std is None:
            raise RuntimeError("condition statistics have not been fitted or loaded")
        return (condition - self.condition_mean) / self.condition_std

    def _fit_condition_statistics(self, observations: torch.Tensor) -> None:
        generator = torch.Generator(device=self.device)
        generator.manual_seed(self.config.seed + 909)
        noisy = self.reference.add_observation_noise(
            observations, generator=generator
        )
        gaussian_mean = self.reference.posterior_mean(noisy)
        condition = self._raw_condition(noisy, gaussian_mean).float()
        self.condition_dimension = int(condition.shape[1])
        if self.config.normalize_condition:
            self.condition_mean = condition.mean(0)
            self.condition_std = condition.std(0).clamp_min(0.001)
        else:
            self.condition_mean = torch.zeros(
                self.condition_dimension, device=self.device
            )
            self.condition_std = torch.ones(
                self.condition_dimension, device=self.device
            )

    def fit(
        self,
        train_observations: torch.Tensor,
        train_coefficients: torch.Tensor,
        validation_observations: torch.Tensor,
        validation_coefficients: torch.Tensor,
        *,
        evaluation_seed: int = 0,
        verbose: bool = True,
    ) -> "MoRF":
        r"""Fit the residual flow from clean observations and modal coefficients.

        Measurement noise uses ``reference.noise_std``. Training uses one seeded
        random stream. Validation noise, initial states, and the time grid are fixed.
        """

        train_observations, train_coefficients = self._validate_pair(
            train_observations, train_coefficients, "train"
        )
        validation_observations, validation_coefficients = self._validate_pair(
            validation_observations, validation_coefficients, "validation"
        )
        self._fit_condition_statistics(train_observations)
        assert self.condition_dimension is not None
        self.network = AdaLNMLP(
            dimension=self.dimension,
            condition_dimension=self.condition_dimension,
            condition_embedding_dimension=self.config.condition_embedding_dimension,
            width=self.config.width,
            depth=self.config.depth,
        ).to(self.device)
        matcher = ConditionalFlowMatcher(sigma=0.0)
        optimizer = torch.optim.AdamW(
            self.network.parameters(),
            lr=self.config.learning_rate,
            weight_decay=1e-4,
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, factor=0.5, patience=60, min_lr=1e-5
        )

        train_generator = torch.Generator(device=self.device)
        train_generator.manual_seed(self.config.seed + 1)
        validation_generator = torch.Generator(device=self.device)
        validation_generator.manual_seed(int(evaluation_seed))
        noisy_validation = self.reference.add_observation_noise(
            validation_observations, generator=validation_generator
        )
        validation_mean = self.reference.posterior_mean(noisy_validation)
        validation_target = self.reference.whiten(
            validation_coefficients, validation_mean
        ).float()
        validation_condition = self._normalized_condition(
            self._raw_condition(noisy_validation, validation_mean)
        )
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
            total = 0.0
            with torch.no_grad():
                for value in time_grid:
                    times = torch.full(
                        (len(validation_target),), float(value), device=self.device
                    )
                    location = (
                        value * validation_target
                        + (1.0 - value) * validation_base
                    )
                    velocity = validation_target - validation_base
                    total += (
                        (
                            self.network(times, location, validation_condition)
                            - velocity
                        )
                        .square()
                        .mean()
                        .item()
                    )
            return total / len(time_grid)

        best_state: dict[str, torch.Tensor] | None = None
        bad_epochs = 0
        started = time.time()
        n_train = len(train_observations)
        self.history = {"epoch": [], "train": [], "validation": []}
        self.best_validation_loss = float("inf")
        for epoch in range(self.config.epochs):
            self.network.train()
            permutation = torch.randperm(
                n_train, device=self.device, generator=train_generator
            )
            total = 0.0
            for start in range(0, n_train, self.config.batch):
                indices = permutation[start : start + self.config.batch]
                count = len(indices)
                observations = self.reference.add_observation_noise(
                    train_observations[indices], generator=train_generator
                )
                gaussian_mean = self.reference.posterior_mean(observations)
                target = self.reference.whiten(
                    train_coefficients[indices], gaussian_mean
                ).float()
                condition = self._normalized_condition(
                    self._raw_condition(observations, gaussian_mean)
                )
                base = torch.randn(
                    count,
                    self.dimension,
                    generator=train_generator,
                    device=self.device,
                )
                times = torch.rand(
                    count, device=self.device, generator=train_generator
                )
                times, location, velocity = (
                    matcher.sample_location_and_conditional_flow(
                        base, target, t=times
                    )
                )
                loss = (
                    self.network(times, location, condition) - velocity
                ).square().mean()
                optimizer.zero_grad()
                loss.backward()
                if self.config.gradient_clip:
                    torch.nn.utils.clip_grad_norm_(
                        self.network.parameters(), self.config.gradient_clip
                    )
                optimizer.step()
                total += loss.item() * count

            training_loss = total / n_train
            current_validation = validation_loss()
            if not math.isfinite(current_validation):
                raise RuntimeError("validation loss became non-finite")
            scheduler.step(current_validation)
            if epoch % 10 == 0 or epoch == self.config.epochs - 1:
                self.history["epoch"].append(epoch)
                self.history["train"].append(training_loss)
                self.history["validation"].append(current_validation)
            if current_validation < self.best_validation_loss - 1e-6:
                self.best_validation_loss = current_validation
                bad_epochs = 0
                best_state = copy.deepcopy(self.network.state_dict())
            else:
                bad_epochs += 1
            if verbose and (epoch % 50 == 0 or epoch == self.config.epochs - 1):
                print(
                    f"epoch={epoch:4d} train={training_loss:.4e} "
                    f"val={current_validation:.4e} "
                    f"best={self.best_validation_loss:.4e} bad={bad_epochs}"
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
        r"""Sample modal coefficients conditioned on observations.

        ``sample_key`` adds a deterministic, domain-specific offset to the seed.
        """

        if self.network is None:
            raise RuntimeError("the residual flow must be fitted or loaded first")
        observations, _ = self.reference._observations(observations)
        count_samples = self.config.n_samples if n_samples is None else int(n_samples)
        count_steps = self.config.n_steps if n_steps is None else int(n_steps)
        chunk_size = self.config.chunk if chunk is None else int(chunk)
        if min(count_samples, count_steps, chunk_size) <= 0:
            raise ValueError("n_samples, n_steps, and chunk must be positive")
        gaussian_mean = self.reference.posterior_mean(observations)
        condition = self._normalized_condition(
            self._raw_condition(observations, gaussian_mean)
        )
        generator = torch.Generator(device=self.device)
        base_seed = self.config.seed + 34_567 if seed is None else int(seed)
        generator.manual_seed(base_seed + sum(ord(character) for character in sample_key))
        output = torch.empty(
            len(observations),
            count_samples,
            self.dimension,
            device=self.device,
            dtype=self.reference.dtype,
        )
        self.network.eval()
        for start in range(0, len(observations), chunk_size):
            count = min(chunk_size, len(observations) - start)
            repeated = condition[start : start + count].repeat_interleave(
                count_samples, dim=0
            )
            base = torch.randn(
                count * count_samples,
                self.dimension,
                generator=generator,
                device=self.device,
            )

            def velocity(time_value: float, state: torch.Tensor) -> torch.Tensor:
                return self.network(time_value, state, repeated)

            residual = integrate_flow(
                velocity,
                base,
                (0.0, 1.0),
                n_steps=count_steps,
                integrator="heun",
            ).reshape(count, count_samples, self.dimension).to(self.reference.dtype)
            output[start : start + count] = (
                gaussian_mean[start : start + count, None, :]
                + self.reference.color(residual)
            )
        return PosteriorSamples(output.contiguous())

    def save(
        self,
        path: str | Path,
        *,
        coefficient_transform: str = "pod",
    ) -> None:
        """Save flow weights, condition statistics, and model settings."""

        if self.network is None:
            raise RuntimeError("cannot save an unfitted model")
        if self.condition_mean is None or self.condition_std is None:
            raise RuntimeError("condition statistics are unavailable")
        torch.save(
            {
                "state_dict": self.network.state_dict(),
                "d": self.dimension,
                "config": asdict(self.config),
                "best_val": self.best_validation_loss,
                "coupling": "independent",
                "cond_mean": self.condition_mean.detach().cpu(),
                "cond_std": self.condition_std.detach().cpu(),
                "coeff_transform": coefficient_transform,
            },
            Path(path),
        )

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        reference: GaussianReference,
        device: torch.device | str | None = None,
        config: MoRFConfig | Mapping[str, object] | None = None,
        coefficient_transform: str = "pod",
    ) -> "MoRF":
        r"""Load flow weights and condition statistics.

        The checkpoint supplies the fitted configuration. Sampling defaults
        can be overridden with ``config``.
        """

        target_device = torch.device(device or reference.device)
        checkpoint = torch.load(
            Path(path), map_location=target_device, weights_only=True
        )
        if checkpoint.pop("coeff_transform") != coefficient_transform:
            raise ValueError("checkpoint coefficient transform differs from the caller")
        if checkpoint.pop("coupling") != "independent":
            raise ValueError("checkpoint must use independent flow coupling")
        if int(checkpoint.pop("d")) != reference.dimension:
            raise ValueError(
                "checkpoint modal dimension does not match GaussianReference"
            )

        typed_config = restore_config(MoRFConfig, checkpoint.pop("config"), config)
        model = cls(reference, typed_config, device=target_device)
        model.best_validation_loss = float(checkpoint.pop("best_val"))
        model.condition_mean = checkpoint.pop("cond_mean").to(target_device).float()
        model.condition_std = checkpoint.pop("cond_std").to(target_device).float()
        model.condition_dimension = int(model.condition_mean.numel())
        model.network = AdaLNMLP(
            dimension=reference.dimension,
            condition_dimension=model.condition_dimension,
            condition_embedding_dimension=typed_config.condition_embedding_dimension,
            width=typed_config.width,
            depth=typed_config.depth,
        ).to(target_device)
        state_dict = checkpoint.pop("state_dict")
        if checkpoint:
            raise ValueError(f"unexpected residual-flow checkpoint fields: {sorted(checkpoint)}")
        model.network.load_state_dict(state_dict)
        model.network.eval()
        return model

    def settings(self) -> dict[str, object]:
        """Return a JSON-serializable summary of model settings."""

        return asdict(self.config)
