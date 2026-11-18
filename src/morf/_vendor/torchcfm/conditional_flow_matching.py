"""Deterministic conditional flow matching from the TorchCFM interface."""

from __future__ import annotations

import torch


def _pad_time(time, state: torch.Tensor):
    if isinstance(time, (float, int)):
        return time
    return time.reshape(-1, *[1] * (state.dim() - 1))


class ConditionalFlowMatcher:
    """Straight-line conditional flow matching."""

    def __init__(self, sigma: float = 0.0) -> None:
        if float(sigma) != 0.0:
            raise ValueError("only deterministic conditional flow matching is supported")
        self.sigma = 0.0

    def sample_location_and_conditional_flow(
        self,
        source: torch.Tensor,
        target: torch.Tensor,
        t: torch.Tensor | None = None,
        return_noise: bool = False,
    ):
        if t is None:
            t = torch.rand(source.shape[0]).type_as(source)
        if len(t) != source.shape[0]:
            raise ValueError("time must have the batch dimension")
        padded = _pad_time(t, source)
        noise = torch.randn_like(source)
        location = padded * target + (1.0 - padded) * source
        velocity = target - source
        if return_noise:
            return t, location, velocity, noise
        return t, location, velocity
