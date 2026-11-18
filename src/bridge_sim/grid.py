"""Bridge geometry, deck parameters, and computational grid."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class Girder:
    """One longitudinal girder represented as distributed deck stiffness.

    Attributes:
        y: Transverse girder centreline in metres.
        EI: Longitudinal flexural rigidity in N m².
        eps: Optional Gaussian spreading width in metres. The solver uses
            ``1.5 * dy`` when this is omitted.
    """

    y: float
    EI: float
    eps: float | None = None


@dataclass
class PlateParams:
    """Geometry and bending stiffness of the orthotropic bridge deck.

    ``L`` and ``B`` are the longitudinal span and transverse width in metres.
    ``D_x``, ``D_y``, ``D_1``, and ``D_k`` are plate rigidities in N m. The
    plate is simply supported at ``x = 0`` and ``x = L`` by the sine expansion;
    transverse edge conditions are selected when constructing the solver.
    """

    L: float
    B: float
    D_x: float
    D_y: float
    D_1: float
    D_k: float
    girders: list[Girder] = field(default_factory=list)

    @property
    def H(self) -> float:
        """Combined twisting/coupling rigidity ``D_1 + 2 D_k`` in N m."""

        return self.D_1 + 2.0 * self.D_k


@dataclass
class GridSpec:
    """Numbers of inclusive grid nodes along the deck span and width.

    Both axes include their two boundary nodes. At least four longitudinal
    and five transverse nodes are required by the sine basis and fourth-order
    finite-difference stencil.
    """

    nx: int = 128
    ny: int = 64

    def __post_init__(self) -> None:
        if self.nx < 4 or self.ny < 5:
            raise ValueError("need nx>=4 and ny>=5 for fourth-order stencils")


def isotropic_deck(E: float, nu: float, t: float) -> tuple[float, float, float, float]:
    """Convert isotropic material constants to plate bending rigidities.

    Args:
        E: Young's modulus in Pa.
        nu: Poisson's ratio (dimensionless).
        t: Plate thickness in metres.

    Returns:
        ``(D_x, D_y, D_1, D_k)`` in N m, using classical thin-plate theory.
    """

    stiffness = E * t**3 / (12.0 * (1.0 - nu**2))
    return (
        stiffness,
        stiffness,
        nu * stiffness,
        0.5 * (1.0 - nu) * stiffness,
    )


def default_bridge(
    L: float = 32.0,
    B: float = 16.0,
    *,
    b_sh: float = 0.75,
    n_girder: int = 5,
    E_deck: float = 30.0e9,
    nu_deck: float = 0.2,
    t_deck: float = 0.25,
    EI_girder: float = 6.0e9,
) -> PlateParams:
    """Construct the bridge geometry and material values used in the study.

    Defaults describe a 32 m by 16 m deck with five longitudinal girders.
    Length-like arguments are in metres, ``E_deck`` is in Pa, and
    ``EI_girder`` is in N m².
    """

    D_x, D_y, D_1, D_k = isotropic_deck(E_deck, nu_deck, t_deck)
    girder_locations = np.linspace(b_sh, B - b_sh, n_girder)
    girders = [Girder(y=float(location), EI=EI_girder) for location in girder_locations]
    return PlateParams(
        L=L,
        B=B,
        D_x=D_x,
        D_y=D_y,
        D_1=D_1,
        D_k=D_k,
        girders=girders,
    )


def lane_centerlines(
    n_lane: int = 4, b_lane: float = 3.5, b_sh: float = 0.75
) -> np.ndarray:
    """Return transverse lane centrelines as an ``(n_lane,)`` metre array.

    ``b_lane`` is the lane width and ``b_sh`` is the shoulder offset measured
    from the ``y = 0`` deck edge.
    """

    return b_sh + (np.arange(1, n_lane + 1) - 0.5) * b_lane


def grid_coords(
    params: PlateParams,
    grid: GridSpec,
    device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.float64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return one-dimensional longitudinal and transverse coordinates.

    The tensors have shapes ``(grid.nx,)`` and ``(grid.ny,)`` and include the
    plate boundaries ``[0, L]`` and ``[0, B]`` in metres.
    """

    x = torch.linspace(0.0, params.L, grid.nx, device=device, dtype=dtype)
    y = torch.linspace(0.0, params.B, grid.ny, device=device, dtype=dtype)
    return x, y


__all__ = [
    "Girder",
    "GridSpec",
    "PlateParams",
    "default_bridge",
    "grid_coords",
    "isotropic_deck",
    "lane_centerlines",
]
