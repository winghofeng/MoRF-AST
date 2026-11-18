"""Physical response fields and FPS40 observations in the Case 1 input files."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from .domains import TARGET_DOMAINS

FIELD_SHAPE = (7, 128, 128)


def target_directory(root: Path, domain: str) -> Path:
    if domain not in TARGET_DOMAINS:
        raise ValueError(
            f"Unknown Case 1 target {domain!r}. Available targets: {', '.join(TARGET_DOMAINS)}"
        )
    return root / "targets" / domain


def _check_ids(ids: np.ndarray, size: int, path: Path) -> None:
    if ids.shape != (size,) or ids.dtype.kind not in "iu":
        raise ValueError(f"{path}: expected {size} integer run IDs")


@dataclass(frozen=True)
class BridgeFieldDataset:
    fields: np.ndarray
    event_ids: np.ndarray

    @classmethod
    def load(
        cls, path: Path, *, validation_ids: np.ndarray | None = None
    ) -> "BridgeFieldDataset":
        """Load a test NPZ, or validation.npz with its IDs from source.pt."""
        size = 800 if validation_ids is None else 1000
        with np.load(path, allow_pickle=False) as data:
            fields = data["fields_full"]
            ids = data["seed_run"] if validation_ids is None else validation_ids
        if fields.shape != (size, *FIELD_SHAPE) or fields.dtype != np.float32:
            raise ValueError(
                f"{path}: expected {size} float32 fields of shape {FIELD_SHAPE}"
            )
        if not np.isfinite(fields).all():
            raise ValueError(f"{path}: nonfinite response fields")
        _check_ids(ids, size, path)
        return cls(fields, ids)

    def __len__(self) -> int:
        return len(self.fields)

    def __getitem__(self, index):
        return self.fields[index]


@dataclass(frozen=True)
class ObservationContext:
    """Physical channel-major sensor values and the run ID of each frame."""

    sensor_values: np.ndarray
    event_ids: np.ndarray

    @classmethod
    def load(cls, path: Path) -> "ObservationContext":
        with np.load(path, allow_pickle=False) as data:
            values, ids = data["sensor_values"], data["seed_run"]
        if values.shape != (1500, 4, 40) or values.dtype != np.float32:
            raise ValueError(
                f"{path}: expected 1500 float32 FPS40 observations of four channels"
            )
        if not np.isfinite(values).all():
            raise ValueError(f"{path}: nonfinite sensor observations")
        _check_ids(ids, len(values), path)
        return cls(values, ids)

    def standardized(self, sensor_scales, *, device="cpu") -> torch.Tensor:
        scales = torch.as_tensor(sensor_scales[:4], device=device, dtype=torch.float64)
        values = torch.as_tensor(self.sensor_values, device=device)
        return (values / scales.reshape(1, 4, 1)).reshape(len(values), 160)
