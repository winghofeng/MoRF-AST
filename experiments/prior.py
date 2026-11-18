from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch

from morf._vendor.torchcfm import ConditionalFlowMatcher
from morf.networks import AdaLNMLP

from .data import save as _write_json


@dataclass(frozen=True)
class GuidancePriorConfig:
    width: int
    depth: int
    epochs: int
    batch: int
    patience: int
    learning_rate: float
    seed: int = 0
    loss_type: str = "v"
    n_samples: int = 256
    n_steps: int = 100
    chunk: int = 8
    sampling_seed: int = 777

    def __post_init__(self) -> None:
        if self.loss_type != "v":
            raise ValueError("guidance_prior.loss_type must be 'v' (velocity matching)")
        for name in ("width", "depth", "epochs", "batch", "patience", "n_samples", "n_steps", "chunk"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"guidance_prior.{name} must be a positive integer")
        if not math.isfinite(self.learning_rate) or self.learning_rate <= 0:
            raise ValueError("guidance_prior.learning_rate must be finite and positive")


def _finite(value, name: str) -> None:
    if isinstance(value, torch.Tensor):
        if not torch.isfinite(value).all():
            raise FloatingPointError(f"Non-finite tensor: {name}")
    elif isinstance(value, dict):
        for key, item in value.items():
            _finite(item, f"{name}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            _finite(item, f"{name}[{index}]")
    elif isinstance(value, (float, int)) and not math.isfinite(value):
        raise FloatingPointError(f"Non-finite value: {name}")


def _check_history(history: dict, best: float) -> None:
    if not history["epoch"] or len({len(v) for v in history.values()}) != 1:
        raise RuntimeError("Training history is empty or has unequal column lengths")
    _finite(history, "history")
    _finite(best, "best_validation_loss")


def _seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_guidance_prior(
    train_coefficients: torch.Tensor,
    validation_coefficients: torch.Tensor,
    settings: dict | GuidancePriorConfig,
    *,
    evaluation_seed: int,
    coefficient_transform: str = "pod",
    progress_path: Path | None = None,
    verbose: bool = True,
) -> tuple[AdaLNMLP, dict]:
    """Fit an unconditional AdaLN flow to straight-line velocities with Adam."""
    config = settings if isinstance(settings, GuidancePriorConfig) else GuidancePriorConfig(**settings)
    device = train_coefficients.device
    train, validation = train_coefficients.float(), validation_coefficients.float()
    _finite(train, "guidance.train")
    _finite(validation, "guidance.validation")
    _seed(config.seed)
    network = AdaLNMLP(
        dimension=train.shape[1],
        condition_dimension=1,
        width=config.width,
        depth=config.depth,
    ).to(device)
    matcher = ConditionalFlowMatcher(sigma=0.0)
    optimizer = torch.optim.Adam(
        network.parameters(), lr=config.learning_rate
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        factor=0.5,
        patience=60,
        min_lr=1e-5,
    )
    train_generator = torch.Generator(device=device).manual_seed(
        config.seed + 1
    )
    validation_generator = torch.Generator(device=device).manual_seed(
        int(evaluation_seed) + 1
    )
    validation_base = torch.randn(
        validation.shape, generator=validation_generator, device=device
    )
    validation_condition = torch.zeros(len(validation), 1, device=device)
    time_grid = torch.linspace(0.02, 0.98, 16, device=device)
    history = {"epoch": [], "train": [], "validation": []}
    best, best_state, bad_epochs = float("inf"), None, 0
    best_epoch = 0
    started = time.perf_counter()
    for epoch in range(config.epochs):
        network.train()
        permutation = torch.randperm(
            len(train), generator=train_generator, device=device
        )
        total = 0.0
        for start in range(0, len(train), config.batch):
            target = train[permutation[start : start + config.batch]]
            base = torch.randn(target.shape, generator=train_generator, device=device)
            times = torch.rand(len(target), generator=train_generator, device=device)
            times, location, velocity = matcher.sample_location_and_conditional_flow(
                base, target, t=times
            )
            prediction = network(
                times, location, torch.zeros(len(target), 1, device=device)
            )
            loss = (prediction - velocity).square().mean()
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Guidance prior training loss became non-finite at epoch {epoch}"
                )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(target)
        train_loss = total / len(train)
        network.eval()
        with torch.no_grad():
            validation_loss = 0.0
            for time_value in time_grid:
                times = torch.full((len(validation),), float(time_value), device=device)
                location = time_value * validation + (1 - time_value) * validation_base
                prediction = network(times, location, validation_condition)
                validation_loss += float(
                    (prediction - (validation - validation_base)).square().mean()
                )
            validation_loss /= len(time_grid)
        _finite(validation_loss, "guidance.validation_loss")
        scheduler.step(validation_loss)
        if validation_loss < best - 1e-6:
            best, best_epoch, bad_epochs = validation_loss, epoch, 0
            best_state = copy.deepcopy(network.state_dict())
        else:
            bad_epochs += 1
        stopped = bad_epochs >= config.patience
        if epoch % 10 == 0 or epoch == config.epochs - 1 or stopped:
            history["epoch"].append(epoch)
            history["train"].append(train_loss)
            history["validation"].append(validation_loss)
        if epoch % 50 == 0 or epoch == config.epochs - 1 or stopped:
            if verbose:
                print(
                    f"guidance_prior epoch={epoch:4d} train={train_loss:.4e} val={validation_loss:.4e} best={best:.4e} bad={bad_epochs}",
                    flush=True,
                )
            if progress_path is not None:
                _write_json(
                    progress_path, {"best_validation_loss": best, "history": history}
                )
        if stopped:
            break
    if best_state is None:
        raise RuntimeError("Guidance prior did not produce a finite fitted state")
    network.load_state_dict(best_state)
    network.eval()
    _check_history(history, best)
    metadata = {
        "best_val": best,
        "hist": history,
        "width": config.width,
        "depth": config.depth,
        "d": int(train.shape[1]),
        "coeff_transform": coefficient_transform,
        "loss_type": config.loss_type,
        "epochs_completed": epoch + 1,
        "best_epoch": best_epoch,
        "elapsed_seconds": time.perf_counter() - started,
        "training_settings": asdict(config),
        "evaluation_seed": evaluation_seed,
    }
    return network, metadata
