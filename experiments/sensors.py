"""Sensor-error interventions on source-standardized observations."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch


@dataclass(frozen=True)
class SensorError:
    kind: str = "nominal"
    magnitude: float = 1.0
    context_only: bool = False

    def __post_init__(self):
        if self.kind not in {
            "nominal",
            "iid",
            "correlated",
            "heteroscedastic",
            "bias",
            "gain",
        }:
            raise ValueError(f"Unknown sensor intervention: {self.kind}")
        if not math.isfinite(self.magnitude):
            raise ValueError("Sensor magnitude must be finite")
        if self.kind == "correlated" and not 0 <= self.magnitude < 1:
            raise ValueError("Correlation must be in [0,1)")
        if self.kind in {"iid", "heteroscedastic", "gain"} and self.magnitude <= 0:
            raise ValueError("Noise and gain multipliers must be positive")
        if self.kind == "nominal" and self.magnitude != 1:
            raise ValueError("Nominal intervention has magnitude one")

    @property
    def key(self):
        return f"{self.kind}_{self.magnitude:g}_{'context' if self.context_only else 'both'}"

    def as_dict(self):
        return dict(asdict(self), key=self.key)


def affected_sites(sensor_count, *, device=None):
    """Select every fourth site in FPS order, starting at index zero."""
    if sensor_count < 1:
        raise ValueError("Positive sensor count required")
    return torch.arange(sensor_count, device=device) % 4 == 0


def noise_std_multipliers(sensor_count, error, *, device=None, dtype=torch.float64):
    scale = torch.ones(sensor_count, device=device, dtype=dtype)
    if error.kind == "iid":
        scale *= error.magnitude
    elif error.kind == "heteroscedastic":
        scale[affected_sites(sensor_count, device=device)] = error.magnitude
        scale /= scale.square().mean().sqrt()
    return scale


def observe(clean, *, nominal_std, seed, error=SensorError(), is_context=False):
    "Return noisy [events,4*k] data without mutating the clean input."
    if (
        clean.ndim != 2
        or clean.shape[1] == 0
        or clean.shape[1] % 4
        or not clean.is_floating_point()
        or not torch.isfinite(clean).all()
    ):
        raise ValueError("Expected finite channel-major [events,4*k] observations")
    if not math.isfinite(nominal_std) or nominal_std <= 0:
        raise ValueError("Nominal noise standard deviation must be positive")
    if error.kind not in {
        "nominal",
        "iid",
        "correlated",
        "heteroscedastic",
        "bias",
        "gain",
    }:
        raise ValueError(error.kind)
    if error.context_only and not is_context:
        error = SensorError()
    if error.kind == "correlated" and not 0 <= error.magnitude < 1:
        raise ValueError("Correlation must be in [0,1)")
    k = clean.shape[1] // 4
    values = clean.reshape(-1, 4, k).clone()
    selected = affected_sites(k, device=clean.device)
    if error.kind == "gain":
        values[:, :, selected] *= error.magnitude
    generator = torch.Generator(device=clean.device).manual_seed(seed)

    independent = torch.randn(
        clean.shape, device=clean.device, dtype=torch.float32, generator=generator
    ).reshape_as(values)
    if error.kind == "correlated":
        common = torch.randn(
            (len(values), 4, 1),
            device=clean.device,
            dtype=torch.float32,
            generator=generator,
        )
        noise = (
            1 - error.magnitude
        ) ** 0.5 * independent + error.magnitude**0.5 * common
    else:
        scale = noise_std_multipliers(
            k, error, device=clean.device, dtype=torch.float32
        )
        noise = independent * scale
    values += nominal_std * noise
    if error.kind == "bias":
        values[:, :, selected] += error.magnitude * nominal_std
    return values.reshape_as(clean)
