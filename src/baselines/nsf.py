"""Conditional neural spline flow on source-standardized modal coefficients."""
from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

from morf import GaussianReference, PosteriorSamples


@dataclass(frozen=True)
class NSFConfig:
    transforms: int = 6
    width: int = 64
    bins: int = 8
    epochs: int = 2000
    patience: int = 250
    batch: int = 512
    learning_rate: float = 5e-4
    gradient_clip: float = 1.0
    n_samples: int = 512
    chunk: int = 8
    seed: int = 0

    def __post_init__(self) -> None:
        for name in ("transforms", "width", "bins", "epochs", "patience", "batch", "n_samples", "chunk"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be positive")
        if self.bins < 2:
            raise ValueError("at least two spline bins are required")
        for name in ("learning_rate", "gradient_clip"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")


class ConditionalNSF:
    r"""Zuko rational-quadratic coupling flow conditioned on sensor observations.

    Fitting adds measurement noise to clean observations. The Gaussian
    reference supplies dimensions, device, and noise scales. The flow
    learns modal coefficients directly from noisy sensor conditions.
    """

    def __init__(self, reference: GaussianReference, config: NSFConfig | dict | None = None,
                 *, device: str | torch.device | None = None) -> None:
        import zuko

        self.config = config if isinstance(config, NSFConfig) else NSFConfig(**(config or {}))
        self.reference = reference.to(device=device or reference.device)
        self.network = zuko.flows.NSF(
            features=self.reference.dimension, context=self.reference.n_observations,
            transforms=self.config.transforms, bins=self.config.bins, passes=2,
            hidden_features=(self.config.width, self.config.width), randperm=True,
        ).to(self.device)
        self.condition_mean: torch.Tensor | None = None
        self.condition_std: torch.Tensor | None = None
        self.best_validation_loss = float("inf")
        self.history: dict[str, list] = {"epoch": [], "train": [], "validation": []}
        self.training_summary: dict = {}

    @property
    def device(self) -> torch.device:
        return self.reference.device

    @property
    def parameter_count(self) -> int:
        return sum(parameter.numel() for parameter in self.network.parameters())

    def _condition(self, observations: torch.Tensor) -> torch.Tensor:
        if self.condition_mean is None or self.condition_std is None:
            raise RuntimeError("fit or load condition statistics before inference")
        observations, _ = self.reference._observations(observations)
        if not torch.isfinite(observations).all():
            raise ValueError("nonfinite sensor observations")
        return (observations.float() - self.condition_mean) / self.condition_std

    def log_prob(self, coefficients: torch.Tensor, observations: torch.Tensor) -> torch.Tensor:
        """Return the conditional log density in modal coordinates."""
        condition = self._condition(observations)
        target = torch.as_tensor(coefficients, device=self.device, dtype=torch.float32)
        if target.shape != (len(condition), self.reference.dimension):
            raise ValueError("coefficient/observation shapes do not match")
        return self.network(condition).log_prob(target)

    def fit(self, train_observations: torch.Tensor, train_coefficients: torch.Tensor,
            validation_observations: torch.Tensor, validation_coefficients: torch.Tensor,
            *, evaluation_seed: int = 7, verbose: bool = True,
            progress: Callable[[dict], None] | None = None) -> "ConditionalNSF":
        train_observations, _ = self.reference._observations(train_observations)
        validation_observations, _ = self.reference._observations(validation_observations)
        targets = torch.as_tensor(train_coefficients, device=self.device, dtype=torch.float32)
        validation_targets = torch.as_tensor(validation_coefficients, device=self.device, dtype=torch.float32)
        for observations, coefficients in ((train_observations, targets), (validation_observations, validation_targets)):
            if len(observations) < 2 or coefficients.shape != (len(observations), self.reference.dimension):
                raise ValueError("At least two paired observations and coefficient vectors with matching dimensions are required")
            if not torch.isfinite(observations).all() or not torch.isfinite(coefficients).all():
                raise ValueError("nonfinite source tensors")
        stats_generator = torch.Generator(device=self.device).manual_seed(self.config.seed + 909)
        noisy_train = self.reference.add_observation_noise(train_observations, generator=stats_generator).float()
        self.condition_mean = noisy_train.mean(0)
        self.condition_std = noisy_train.std(0).clamp_min(.001)
        validation_generator = torch.Generator(device=self.device).manual_seed(int(evaluation_seed))
        noisy_validation = self.reference.add_observation_noise(validation_observations, generator=validation_generator)
        train_generator = torch.Generator(device=self.device).manual_seed(self.config.seed + 1)
        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.config.learning_rate)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=.5, patience=60, min_lr=1e-5)
        best_state, best_epoch, bad_epochs, updates = None, -1, 0, 0
        self.best_validation_loss = float("inf")
        self.history = {"epoch": [], "train": [], "validation": []}
        started = time.monotonic()
        for epoch in range(self.config.epochs):
            self.network.train()
            permutation = torch.randperm(len(targets), device=self.device, generator=train_generator)
            training_sum = 0.
            for start in range(0, len(targets), self.config.batch):
                indices = permutation[start:start + self.config.batch]
                noisy = self.reference.add_observation_noise(train_observations[indices], generator=train_generator)
                loss = -self.log_prob(targets[indices], noisy).mean() / self.reference.dimension
                if not torch.isfinite(loss):
                    raise FloatingPointError("NSF training NLL is nonfinite")
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.config.gradient_clip,
                                               error_if_nonfinite=True)
                optimizer.step()
                training_sum += float(loss.detach()) * len(indices)
                updates += 1
            self.network.eval()
            with torch.no_grad():
                validation_sum = sum(
                    float(-self.log_prob(validation_targets[first:first + self.config.batch],
                                         noisy_validation[first:first + self.config.batch]).sum())
                    for first in range(0, len(validation_targets), self.config.batch)
                )
            score = validation_sum / (len(validation_targets) * self.reference.dimension)
            if not math.isfinite(score):
                raise FloatingPointError("NSF validation NLL is nonfinite")
            scheduler.step(score)
            self.history["epoch"].append(epoch)
            self.history["train"].append(training_sum / len(targets))
            self.history["validation"].append(score)
            if score < self.best_validation_loss - 1e-6:
                self.best_validation_loss, best_epoch, bad_epochs = score, epoch, 0
                best_state = copy.deepcopy(self.network.state_dict())
            else:
                bad_epochs += 1
            record = {"epoch": epoch, "best_epoch": best_epoch, "validation_nll_per_dimension": score,
                      "best_validation_nll_per_dimension": self.best_validation_loss,
                      "optimizer_updates": updates, "elapsed_seconds": time.monotonic() - started}
            if progress is not None:
                progress(record)
            if verbose and (epoch % 50 == 0 or bad_epochs >= self.config.patience):
                print(f"NSF {record}", flush=True)
            if bad_epochs >= self.config.patience:
                break
        if best_state is None:
            raise RuntimeError("NSF training produced no valid checkpoint")
        self.network.load_state_dict(best_state)
        self.network.eval()
        self.training_summary = {**record, "epochs_completed": epoch + 1,
                                 "selection_objective": "source_validation_NLL_per_dimension",
                                 "parameter_count": self.parameter_count,
                                 "train_fraction_abs_coefficient_above_5": float((targets.abs() > 5).float().mean()),
                                 "validation_fraction_abs_coefficient_above_5": float((validation_targets.abs() > 5).float().mean())}
        return self

    @torch.no_grad()
    def sample_posterior(self, observations: torch.Tensor, *, n_samples: int | None = None,
                         seed: int | None = None, chunk: int | None = None,
                         sample_key: str = "") -> PosteriorSamples:
        count = self.config.n_samples if n_samples is None else int(n_samples)
        chunk = self.config.chunk if chunk is None else int(chunk)
        if count < 1 or chunk < 1:
            raise ValueError("positive sample and chunk counts required")
        condition = self._condition(observations)
        seed = self.config.seed + 12345 if seed is None else int(seed)
        if sample_key:
            stream = np.random.SeedSequence(list(sample_key.encode("utf-8")))
            seed += int(stream.generate_state(1)[0])
        # Zuko distributions use torch's global RNG; isolate and restore it.
        devices = [self.device.index if self.device.index is not None else torch.cuda.current_device()] if self.device.type == "cuda" else []
        output = []
        self.network.eval()
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            if devices:
                torch.cuda.default_generators[devices[0]].manual_seed(seed)
            for first in range(0, len(condition), chunk):
                sampled = self.network(condition[first:first + chunk]).sample((count,))
                output.append(sampled.permute(1, 0, 2).double())
        values = torch.cat(output) if output else torch.empty(0, count, self.reference.dimension, device=self.device, dtype=torch.float64)
        if not torch.isfinite(values).all():
            raise FloatingPointError("nonfinite NSF posterior samples")
        return PosteriorSamples(values.contiguous())

    def save(self, path: str | Path, *, coefficient_transform: str = "pod") -> None:
        if self.condition_mean is None or self.condition_std is None:
            raise RuntimeError("cannot save an unfitted NSF")
        torch.save({"config": asdict(self.config), "dimension": self.reference.dimension,
                    "observations": self.reference.n_observations, "coeff_transform": coefficient_transform,
                    "state_dict": {key: value.detach().cpu() for key, value in self.network.state_dict().items()},
                    "condition_mean": self.condition_mean.cpu(), "condition_std": self.condition_std.cpu(),
                    "best_validation_loss": self.best_validation_loss, "history": self.history,
                    "training_summary": self.training_summary}, Path(path))

    @classmethod
    def load(cls, path: str | Path, *, reference: GaussianReference,
             device: str | torch.device | None = None, coefficient_transform: str = "pod") -> "ConditionalNSF":
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        if (payload["dimension"], payload["observations"], payload["coeff_transform"]) != (
                reference.dimension, reference.n_observations, coefficient_transform):
            raise ValueError("NSF checkpoint coordinate system differs from the reference")
        model = cls(reference, payload["config"], device=device)
        model.network.load_state_dict(payload["state_dict"])
        model.network.eval()
        model.condition_mean = payload["condition_mean"].to(model.device)
        model.condition_std = payload["condition_std"].to(model.device)
        model.best_validation_loss = payload["best_validation_loss"]
        model.history = payload["history"]
        model.training_summary = payload["training_summary"]
        return model
