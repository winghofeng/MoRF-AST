"""Fixed-step ODE integration for flow-matching velocity fields."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import torch


def integrate_flow(
    velocity: Callable[[float, torch.Tensor], torch.Tensor],
    initial_state: torch.Tensor,
    time_span: tuple[float, float] = (0.0, 1.0),
    *,
    n_steps: int = 100,
    integrator: Literal["heun", "euler"] = "heun",
) -> torch.Tensor:
    """Integrate a velocity field with deterministic Euler or Heun steps."""

    if n_steps <= 0:
        raise ValueError("n_steps must be positive")
    if integrator not in {"heun", "euler"}:
        raise ValueError(f"unknown integrator: {integrator!r}")
    start, end = time_span
    step_size = (end - start) / n_steps
    state = initial_state
    for step in range(n_steps):
        time_a = start + step * step_size
        time_b = (
            min(time_a + step_size, end)
            if step_size >= 0
            else max(time_a + step_size, end)
        )
        velocity_a = velocity(time_a, state)
        if integrator == "heun":
            velocity_b = velocity(time_b, state + step_size * velocity_a)
            state = state + 0.5 * step_size * (velocity_a + velocity_b)
        else:
            state = state + step_size * velocity_a
    return state
