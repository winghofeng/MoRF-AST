"""Spatial wheel-load distributions on the bridge deck."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from .traffic import TrafficSnapshot

DEFAULT_LOAD_WIDTH = 0.2


def _cell_area(x: torch.Tensor, y: torch.Tensor) -> tuple[float, float]:
    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    return (dx, dy)


def gaussian_patch(
    x: torch.Tensor,
    y: torch.Tensor,
    x0: float,
    y0: float,
    P: float = 1.0,
    sigma_x: float = 0.15,
    sigma_y: float = 0.15,
) -> torch.Tensor:
    """Distribute a wheel force as a normalized Gaussian pressure patch.

    Args:
        x: Longitudinal grid coordinates in metres, shape ``(nx,)``.
        y: Transverse grid coordinates in metres, shape ``(ny,)``.
        x0: Longitudinal wheel position in metres.
        y0: Transverse wheel position in metres.
        P: Total downward wheel force in N.
        sigma_x: Longitudinal Gaussian width in metres.
        sigma_y: Transverse Gaussian width in metres.

    Returns:
        Pressure field of shape ``(nx, ny)`` in N/m². Its rectangle-rule
        integral over the grid equals ``P``.
    """

    dx, dy = _cell_area(x, y)
    gx = torch.exp(-0.5 * ((x - x0) / sigma_x) ** 2)
    gy = torch.exp(-0.5 * ((y - y0) / sigma_y) ** 2)
    patch = gx[:, None] * gy[None, :]
    return P * patch / (patch.sum() * dx * dy)


def rect_patch(
    x: torch.Tensor,
    y: torch.Tensor,
    x0: float,
    y0: float,
    P: float = 1.0,
    a_c: float = 0.4,
    b_c: float = 0.4,
) -> torch.Tensor:
    """Distribute a wheel force uniformly over a rectangular contact patch.

    ``x`` and ``y`` are one-dimensional metre coordinates; ``a_c`` and
    ``b_c`` are the longitudinal and transverse contact lengths in metres.
    The returned ``(nx, ny)`` pressure is in N/m² and integrates to ``P``.
    If no grid node intersects the rectangle, a Gaussian patch with half-width
    standard deviations is used to avoid a zero load.
    """

    dx, dy = _cell_area(x, y)
    ix = (torch.abs(x - x0) <= 0.5 * a_c).to(x.dtype)
    iy = (torch.abs(y - y0) <= 0.5 * b_c).to(y.dtype)
    patch = ix[:, None] * iy[None, :]
    total = patch.sum() * dx * dy
    if float(total) == 0.0:
        return gaussian_patch(x, y, x0, y0, P, 0.5 * a_c, 0.5 * b_c)
    return P * patch / total


def snapshot_to_q(
    snapshot: TrafficSnapshot,
    x: torch.Tensor,
    y: torch.Tensor,
    sigma: float = 0.3,
    patch: str = "gaussian",
) -> torch.Tensor:
    """Rasterize all on-deck wheel forces into one pressure field.

    ``x`` and ``y`` are one-dimensional grid coordinates in metres. Every
    wheel in ``snapshot`` contributes either a Gaussian patch with standard
    deviation ``sigma`` or a rectangular patch of side ``2 * sigma``. Wheel
    positions must lie within the transverse deck interval ``[0, y[-1]]``.

    Returns:
        A tensor of shape ``(x.numel(), y.numel())`` in N/m² on the same
        device and with the same dtype as ``x``.
    """

    load = torch.zeros(x.numel(), y.numel(), device=x.device, dtype=x.dtype)
    if snapshot.n_wheels == 0:
        return load
    deck_width = float(y[-1])
    wheel_y = snapshot.wheel_y
    if wheel_y.min() < 0.0 or wheel_y.max() > deck_width:
        raise ValueError(
            f"wheel y outside deck [0, {deck_width}]: "
            f"min={wheel_y.min():.3f}, max={wheel_y.max():.3f}"
        )
    for wheel_x, transverse, force in zip(
        snapshot.wheel_x, snapshot.wheel_y, snapshot.wheel_P
    ):
        if patch == "gaussian":
            contribution = gaussian_patch(
                x,
                y,
                float(wheel_x),
                float(transverse),
                P=float(force),
                sigma_x=sigma,
                sigma_y=sigma,
            )
        elif patch == "rect":
            contribution = rect_patch(
                x,
                y,
                float(wheel_x),
                float(transverse),
                P=float(force),
                a_c=2.0 * sigma,
                b_c=2.0 * sigma,
            )
        else:
            raise ValueError(f"unknown patch type {patch!r}")
        load = load + contribution
    return load


__all__ = ["DEFAULT_LOAD_WIDTH", "gaussian_patch", "rect_patch", "snapshot_to_q"]
