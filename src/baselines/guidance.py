"""Posterior guidance baseline for an unconditional coefficient flow."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import torch

from morf import PosteriorSamples
from morf.integrators import integrate_flow
from morf.networks import AdaLNMLP


def _variance_schedule(variant: str, time: float, floor: float) -> float:
    """Evaluate the scalar ΠGDM guidance variance schedule."""

    remaining = max(1.0 - float(time), floor)
    if variant == "qd":
        return remaining**2
    if variant == "ld":
        return remaining
    if variant == "const":
        return 1.0
    raise ValueError(f"unknown guidance variant: {variant!r}")


class GuidanceBaseline:
    r"""Condition an unconditional modal flow on sparse observations.

    ``observation_matrix`` has shape ``(n_observations, n_modes)``.
    ``observation_offset`` is subtracted from each observation before
    guidance. The network maps modal states to velocities of the same shape.
    """

    def __init__(
        self,
        network: AdaLNMLP,
        *,
        observation_matrix: torch.Tensor,
        observation_offset: torch.Tensor,
        noise_std: float,
        n_samples: int = 256,
        n_steps: int = 100,
        chunk: int = 8,
        seed: int = 777,
        loss_type: Literal["v", "x1"] = "v",
    ) -> None:
        try:
            network_parameter = next(network.parameters())
        except StopIteration as exc:
            raise ValueError("network must have trainable parameters") from exc
        matrix = torch.as_tensor(
            observation_matrix,
            dtype=network_parameter.dtype,
            device=network_parameter.device,
        )
        if matrix.ndim != 2 or not matrix.is_floating_point():
            raise ValueError("observation_matrix must be a floating 2-D tensor")
        offset = torch.as_tensor(observation_offset, dtype=matrix.dtype, device=matrix.device)
        if offset.shape != (matrix.shape[0],):
            raise ValueError("observation_offset has the wrong shape")
        if noise_std <= 0 or min(n_samples, n_steps, chunk) <= 0:
            raise ValueError("noise_std, n_samples, n_steps, and chunk must be positive")
        if loss_type not in {"v", "x1"}:
            raise ValueError("loss_type must be 'v' or 'x1'")
        self.network = network.to(matrix.device)
        self.network.eval()
        self.observation_matrix = matrix
        self.observation_offset = offset
        self.noise_std = float(noise_std)
        self.n_samples = int(n_samples)
        self.n_steps = int(n_steps)
        self.chunk = int(chunk)
        self.seed = int(seed)
        self.loss_type = loss_type

    @property
    def device(self) -> torch.device:
        """Device used by the observation operator and unconditional flow."""

        return self.observation_matrix.device

    @property
    def dimension(self) -> int:
        """Number of modal coefficients propagated by the guided flow."""

        return int(self.observation_matrix.shape[1])

    @classmethod
    def load(
        cls,
        path: str | Path,
        *,
        observation_matrix: torch.Tensor,
        observation_offset: torch.Tensor,
        noise_std: float,
        device: str | torch.device | None = None,
        coefficient_transform: str = "pod",
        n_samples: int | None = None,
        n_steps: int | None = None,
        chunk: int | None = None,
        seed: int | None = None,
    ) -> "GuidanceBaseline":
        """Load an unconditional flow checkpoint for guided sampling."""

        target_device = torch.device(device or observation_matrix.device)
        checkpoint = torch.load(Path(path), map_location=target_device, weights_only=True)
        if checkpoint["coeff_transform"] != coefficient_transform:
            raise ValueError("checkpoint coefficient transform differs from the caller")
        trained = checkpoint["training_settings"]
        if any(checkpoint[key] != trained[key] for key in ("loss_type", "width", "depth")):
            raise ValueError("guidance checkpoint differs from its training settings")
        if int(checkpoint["d"]) != observation_matrix.shape[-1]:
            raise ValueError("checkpoint modal dimension differs from the observation operator")
        network = AdaLNMLP(
            dimension=int(checkpoint["d"]),
            condition_dimension=1,
            width=int(checkpoint["width"]),
            depth=int(checkpoint["depth"]),
        ).to(target_device)
        network.load_state_dict(checkpoint["state_dict"])
        return cls(
            network,
            observation_matrix=observation_matrix.to(target_device),
            observation_offset=observation_offset.to(target_device),
            noise_std=noise_std,
            n_samples=trained["n_samples"] if n_samples is None else n_samples,
            n_steps=trained["n_steps"] if n_steps is None else n_steps,
            chunk=trained["chunk"] if chunk is None else chunk,
            seed=trained["sampling_seed"] if seed is None else seed,
            loss_type=checkpoint["loss_type"],
        )

    def _unconditional_velocity(
        self,
        time: float | torch.Tensor,
        state: torch.Tensor,
    ) -> torch.Tensor:
        """Evaluate the unconditional flow using a zero dummy condition."""

        condition = torch.zeros(len(state), 1, device=state.device, dtype=state.dtype)
        return self.network(time, state, condition)

    def _model_velocity(self, time: float, state: torch.Tensor, floor: float) -> torch.Tensor:
        """Convert endpoint predictions to velocity when required by a checkpoint."""

        prediction = self._unconditional_velocity(time, state)
        if self.loss_type == "v":
            return prediction
        return (prediction - state) / max(1.0 - time, floor)

    def _guided_velocity(self, repeated_observations: torch.Tensor, variant: str, floor: float):
        """Build the guided velocity closure for one flattened sample batch."""

        matrix = self.observation_matrix
        observation_count = matrix.shape[0]
        noise_variance = self.noise_std**2
        matrix_product = matrix @ matrix.T
        identity = torch.eye(observation_count, device=self.device, dtype=matrix.dtype)

        def velocity(time: float, state: torch.Tensor) -> torch.Tensor:
            remaining = max(1.0 - float(time), floor)
            variance = _variance_schedule(variant, time, floor)
            with torch.no_grad():
                base_velocity = self._model_velocity(time, state, floor)
                endpoint = state + remaining * base_velocity
                residual = repeated_observations - endpoint @ matrix.T
                system = (
                    noise_variance * identity
                    + variance * matrix_product
                    + 1e-8 * identity
                )
                cholesky = torch.linalg.cholesky(system)
                weights = torch.cholesky_solve(residual.T, cholesky).T
                correction = variance * (weights @ matrix) / remaining
            return base_velocity + correction

        return velocity

    @torch.no_grad()
    def sample_posterior(
        self,
        observations: torch.Tensor,
        *,
        variant: Literal["qd", "ld", "const"] = "qd",
        n_samples: int | None = None,
        n_steps: int | None = None,
        chunk: int | None = None,
        seed: int | None = None,
        one_minus_time_floor: float = 1e-6,
    ) -> PosteriorSamples:
        """Sample guided modal coefficients for sparse observations.

        Input shape is ``(batch, n_observations)`` and output shape is
        ``(batch, n_samples, n_modes)``.  A single generator stream is advanced
        across observation chunks, so changing ``chunk`` changes batching but
        not the initial seed policy.
        """

        observations = torch.as_tensor(
            observations,
            dtype=self.observation_matrix.dtype,
            device=self.device,
        )
        expected_observations = self.observation_matrix.shape[0]
        if observations.ndim != 2 or observations.shape[1] != expected_observations:
            raise ValueError("observations have the wrong shape")
        sample_count = self.n_samples if n_samples is None else int(n_samples)
        step_count = self.n_steps if n_steps is None else int(n_steps)
        chunk_size = self.chunk if chunk is None else int(chunk)
        if min(sample_count, step_count, chunk_size) <= 0 or one_minus_time_floor <= 0:
            raise ValueError("sampling counts and one_minus_time_floor must be positive")
        centered = observations - self.observation_offset[None]
        posterior_coefficients = torch.empty(
            len(centered),
            sample_count,
            self.dimension,
            device=self.device,
            dtype=torch.float64,
        )
        generator = torch.Generator(device=self.device)
        generator.manual_seed(self.seed if seed is None else int(seed))
        for start in range(0, len(centered), chunk_size):
            observation_batch = centered[start : start + chunk_size]
            batch_size = len(observation_batch)
            repeated_observations = observation_batch.repeat_interleave(
                sample_count,
                dim=0,
            )
            initial_coefficients = torch.randn(
                batch_size * sample_count,
                self.dimension,
                generator=generator,
                device=self.device,
            )
            velocity = self._guided_velocity(
                repeated_observations,
                variant,
                one_minus_time_floor,
            )
            sampled_coefficients = integrate_flow(
                velocity,
                initial_coefficients,
                n_steps=step_count,
                integrator="heun",
            )
            posterior_coefficients[
                start : start + batch_size
            ] = sampled_coefficients.reshape(
                batch_size,
                sample_count,
                self.dimension,
            ).double()
        return PosteriorSamples(posterior_coefficients.contiguous())
