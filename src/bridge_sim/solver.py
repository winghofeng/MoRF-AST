"""Quasi-static orthotropic plate solver for bridge response fields."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch

from .grid import GridSpec, PlateParams, grid_coords

FIELD_NAMES = (
    "w",
    "kappa_x",
    "kappa_y",
    "kappa_xy",
    "M_x",
    "M_y",
    "M_xy",
)


def create_default_solver(
    device: str | torch.device | None = None,
) -> tuple["QuasiStaticPlateSolver", PlateParams, torch.Tensor, torch.Tensor]:
    r"""Construct the 32 m by 16 m, five-girder plate model on a 128 by 128 grid.

    Longitudinal edges are simply supported and transverse edges are free.
    ``device=None`` selects CUDA when available, otherwise CPU. Returns
    the solver, plate parameters, and longitudinal/transverse coordinates.
    """

    selected = device or ("cuda" if torch.cuda.is_available() else "cpu")
    from .grid import default_bridge

    parameters = default_bridge()
    grid = GridSpec(nx=128, ny=128)
    solver = QuasiStaticPlateSolver(
        parameters,
        grid,
        device=selected,
        bc_y="free",
    )
    return solver, parameters, solver.x, solver.y


@dataclass
class PlateSolution:
    """Displacement and second derivatives for one load realization.

    Every tensor has shape ``(nx, ny)``. ``w`` is transverse displacement in
    metres, ``w_xx`` and ``w_yy`` are bending derivatives in 1/m, and ``w_xy``
    is the mixed derivative in 1/m. Positive curvatures follow
    ``kappa_x = -w_xx``, ``kappa_y = -w_yy``, and
    ``kappa_xy = -2 w_xy``.
    """

    w: torch.Tensor
    w_xx: torch.Tensor
    w_yy: torch.Tensor
    w_xy: torch.Tensor
    params: PlateParams

    def fields(self) -> dict[str, torch.Tensor]:
        r"""Return displacement, curvature, and moment fields.

        Displacement is in metres, curvatures in 1/m, and plate moments in
        N m/m (equivalently N).
        """

        p = self.params
        return {
            "w": self.w,
            "kappa_x": -self.w_xx,
            "kappa_y": -self.w_yy,
            "kappa_xy": -2.0 * self.w_xy,
            "M_x": -p.D_x * self.w_xx - p.D_1 * self.w_yy,
            "M_y": -p.D_1 * self.w_xx - p.D_y * self.w_yy,
            "M_xy": -2.0 * p.D_k * self.w_xy,
        }

    def stack(self) -> torch.Tensor:
        """Stack response fields in ``FIELD_NAMES`` order as ``(7, nx, ny)``."""

        fields = self.fields()
        return torch.stack([fields[name] for name in FIELD_NAMES], dim=0)


def sensor_response_batch(
    output: Mapping[str, torch.Tensor],
    parameters: PlateParams,
    response_channels: Sequence[int] | torch.Tensor,
    rows: Sequence[int] | torch.Tensor,
    columns: Sequence[int] | torch.Tensor,
) -> torch.Tensor:
    """Evaluate selected response channels at paired sensor grid indices.

    Args:
        output: Raw solver batch with ``w``, ``w_xx``, ``w_yy``, and ``w_xy``
            tensors, each shaped ``(batch, nx, ny)``.
        parameters: Plate rigidities used to convert derivatives to moments.
        response_channels: Indices into ``FIELD_NAMES`` for the desired sensor
            response channels, shape ``(n_channels,)``.
        rows: Longitudinal grid indices, shape ``(n_sensors,)``.
        columns: Transverse grid indices paired with ``rows``, shape
            ``(n_sensors,)``.

    Returns:
        Tensor shaped ``(batch, n_channels, n_sensors)`` on the input device.
        Channel units follow :meth:`PlateSolution.fields`.
    """

    by_channel = {
        0: output["w"],
        1: -output["w_xx"],
        2: -output["w_yy"],
        3: -2.0 * output["w_xy"],
        4: (
            -parameters.D_x * output["w_xx"]
            - parameters.D_1 * output["w_yy"]
        ),
        5: (
            -parameters.D_1 * output["w_xx"]
            - parameters.D_y * output["w_yy"]
        ),
        6: -2.0 * parameters.D_k * output["w_xy"],
    }
    fields = torch.stack(
        [by_channel[int(channel)] for channel in response_channels],
        dim=1,
    )
    return fields[:, :, rows, columns]


class QuasiStaticPlateSolver:
    """Solve the orthotropic plate equation by a Levy-type discretization.

    A sine expansion enforces simply supported longitudinal boundaries at
    ``x = 0`` and ``x = L``. Fourth- and second-order finite differences act
    along ``y``. ``bc_y='free'`` imposes zero transverse moment and effective
    shear at ``y = 0, B``; ``bc_y='ss'`` imposes zero displacement and bending
    derivative at those edges. Loads are pressure fields in N/m².
    """

    def __init__(
        self,
        params: PlateParams,
        grid: GridSpec,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float64,
        bc_y: str = "free",
    ):
        """Initialize geometry, spectral bases, and transverse operators."""

        if bc_y not in ("free", "ss"):
            raise ValueError("bc_y must be 'free' or 'ss'")
        self.params = params
        self.grid = grid
        self.device = torch.device(device)
        self.dtype = dtype
        self.bc_y = bc_y

        x, y = grid_coords(params, grid, device=self.device, dtype=dtype)
        self.x, self.y = (x, y)
        self.nx, self.ny = (grid.nx, grid.ny)
        self.h = float(y[1] - y[0])
        self.N = self.ny - 1
        self.P = self.ny + 4

        M = self.nx - 2
        self.M = M
        m = torch.arange(1, M + 1, device=self.device, dtype=dtype)
        self.beta = m * torch.pi / params.L
        self.beta2 = self.beta**2
        self.beta4 = self.beta**4

        k = torch.arange(self.nx, device=self.device, dtype=dtype)
        ang = torch.pi * torch.outer(k, m) / (self.nx - 1)
        self.S_full = torch.sin(ang)
        self.C_full = torch.cos(ang)
        self.S_ana = 2.0 / (self.nx - 1) * torch.sin(ang).T

        self.kappa_g = self._build_kappa_g()
        self._build_operators()

    def _build_kappa_g(self) -> torch.Tensor:
        y = self.y
        kg = torch.zeros(self.ny, device=self.device, dtype=self.dtype)
        for girder in self.params.girders:
            eps = girder.eps if girder.eps is not None else 1.5 * self.h
            bump = torch.exp(-0.5 * ((y - girder.y) / eps) ** 2)
            kg = kg + girder.EI * bump / (bump.sum() * self.h)
        return kg

    def _build_operators(self) -> None:
        P, N, h = (self.P, self.N, self.h)
        dtype, device = (self.dtype, self.device)
        D4 = torch.zeros(P, P, device=device, dtype=dtype)
        D2 = torch.zeros(P, P, device=device, dtype=dtype)
        BC0 = torch.zeros(P, P, device=device, dtype=dtype)
        BC1 = torch.zeros(P, P, device=device, dtype=dtype)
        s4 = torch.tensor(
            [1.0, -4.0, 6.0, -4.0, 1.0],
            device=device,
            dtype=dtype,
        ) / h**4
        s2 = torch.tensor(
            [1.0, -2.0, 1.0],
            device=device,
            dtype=dtype,
        ) / h**2

        for j in range(N + 1):
            row = j + 2
            D4[row, j : j + 5] = s4
            D2[row, j + 1 : j + 4] = s2

        p = self.params
        if self.bc_y == "free":
            rL = p.D_1 / p.D_y
            rV = (p.D_1 + 4.0 * p.D_k) / p.D_y
            BC0[0, 1], BC0[0, 2], BC0[0, 3] = (
                1 / h**2,
                -2 / h**2,
                1 / h**2,
            )
            BC1[0, 2] = -rL
            BC0[1, 0], BC0[1, 1], BC0[1, 3], BC0[1, 4] = (
                -1 / (2 * h**3),
                1 / h**3,
                -1 / h**3,
                1 / (2 * h**3),
            )
            BC1[1, 1], BC1[1, 3] = (
                rV / (2 * h),
                -rV / (2 * h),
            )
            BC0[N + 3, N + 1], BC0[N + 3, N + 2], BC0[N + 3, N + 3] = (
                1 / h**2,
                -2 / h**2,
                1 / h**2,
            )
            BC1[N + 3, N + 2] = -rL
            (
                BC0[N + 4, N],
                BC0[N + 4, N + 1],
                BC0[N + 4, N + 3],
                BC0[N + 4, N + 4],
            ) = (
                -1 / (2 * h**3),
                1 / h**3,
                -1 / h**3,
                1 / (2 * h**3),
            )
            BC1[N + 4, N + 1], BC1[N + 4, N + 3] = (
                rV / (2 * h),
                -rV / (2 * h),
            )
        else:
            BC0[0, 2] = 1.0
            BC0[1, 1], BC0[1, 2], BC0[1, 3] = (
                1 / h**2,
                -2 / h**2,
                1 / h**2,
            )
            BC0[N + 3, N + 2] = 1.0
            BC0[N + 4, N + 1], BC0[N + 4, N + 2], BC0[N + 4, N + 3] = (
                1 / h**2,
                -2 / h**2,
                1 / h**2,
            )

        self.D4, self.D2, self.BC0, self.BC1 = (D4, D2, BC0, BC1)
        self.a4 = p.D_y

    def solve(self, q: torch.Tensor) -> PlateSolution:
        """Solve one pressure field ``q`` with shape ``(nx, ny)``.

        The input is converted to the solver device and dtype. The returned
        displacement and derivative fields retain the full boundary-inclusive
        grid.
        """

        q = q.to(self.device, self.dtype)
        N, P = (self.N, self.P)
        M = self.M
        Q = self.S_ana @ q
        a2 = -2.0 * self.params.H * self.beta2
        A = (self.a4 * self.D4)[None].expand(M, P, P).clone()
        A = A + a2[:, None, None] * self.D2[None]
        A = A + self.BC0[None] + self.beta2[:, None, None] * self.BC1[None]
        Zvec = torch.zeros(M, P, device=self.device, dtype=self.dtype)
        Zvec[:, 2 : N + 3] = self.beta4[:, None] * (
            self.params.D_x + self.kappa_g[None, :]
        )
        A = A + torch.diag_embed(Zvec)

        b = torch.zeros(M, P, device=self.device, dtype=self.dtype)
        b[:, 2 : N + 3] = Q
        U = torch.linalg.solve(A, b.unsqueeze(-1)).squeeze(-1)
        W = U[:, 2 : N + 3]
        h = self.h
        Wp = (U[:, 3 : N + 4] - U[:, 1 : N + 2]) / (2 * h)
        Wpp = (
            U[:, 3 : N + 4]
            - 2 * U[:, 2 : N + 3]
            + U[:, 1 : N + 2]
        ) / h**2

        w = self.S_full @ W
        w_xx = self.S_full @ (-self.beta2[:, None] * W)
        w_yy = self.S_full @ Wpp
        w_xy = self.C_full @ (self.beta[:, None] * Wp)
        return PlateSolution(
            w=w,
            w_xx=w_xx,
            w_yy=w_yy,
            w_xy=w_xy,
            params=self.params,
        )

    def _assemble_A(self) -> torch.Tensor:
        N, P, M = (self.N, self.P, self.M)
        a2 = -2.0 * self.params.H * self.beta2
        A = (self.a4 * self.D4)[None].expand(M, P, P).clone()
        A = A + a2[:, None, None] * self.D2[None]
        A = A + self.BC0[None] + self.beta2[:, None, None] * self.BC1[None]
        Zvec = torch.zeros(M, P, device=self.device, dtype=self.dtype)
        Zvec[:, 2 : N + 3] = self.beta4[:, None] * (
            self.params.D_x + self.kappa_g[None, :]
        )
        return A + torch.diag_embed(Zvec)

    def _lu(self):
        if getattr(self, "_lu_cache", None) is None:
            self._lu_cache = torch.linalg.lu_factor(self._assemble_A())
        return self._lu_cache

    def solve_batch(self, q_stack: torch.Tensor) -> dict[str, torch.Tensor]:
        """Solve a batch of pressure fields shaped ``(batch, nx, ny)``.

        The system matrix is LU-factorized once and reused for every load.
        Returned values are the raw fields ``w``, ``w_xx``, ``w_yy``, and
        ``w_xy``, each shaped ``(batch, nx, ny)``.
        """

        q = q_stack.to(self.device, self.dtype)
        if q.ndim != 3:
            raise ValueError(
                f"solve_batch expects (B, nx, ny), got {tuple(q.shape)}"
            )

        N, P, M, h = (self.N, self.P, self.M, self.h)
        batch_size = q.shape[0]
        Q = torch.einsum("mn,bnj->bmj", self.S_ana, q)
        b = q.new_zeros(batch_size, M, P)
        b[:, :, 2 : N + 3] = Q
        LU, piv = self._lu()
        rhs = b.permute(1, 2, 0)
        U = torch.linalg.lu_solve(LU, piv, rhs).permute(2, 0, 1)
        W = U[:, :, 2 : N + 3]
        Wp = (U[:, :, 3 : N + 4] - U[:, :, 1 : N + 2]) / (2 * h)
        Wpp = (
            U[:, :, 3 : N + 4]
            - 2 * U[:, :, 2 : N + 3]
            + U[:, :, 1 : N + 2]
        ) / h**2

        w = torch.einsum("xm,bmy->bxy", self.S_full, W)
        w_xx = torch.einsum(
            "xm,bmy->bxy",
            self.S_full,
            -self.beta2[None, :, None] * W,
        )
        w_yy = torch.einsum("xm,bmy->bxy", self.S_full, Wpp)
        w_xy = torch.einsum(
            "xm,bmy->bxy",
            self.C_full,
            self.beta[None, :, None] * Wp,
        )
        return {
            "w": w,
            "w_xx": w_xx,
            "w_yy": w_yy,
            "w_xy": w_xy,
        }


__all__ = [
    "FIELD_NAMES",
    "PlateSolution",
    "QuasiStaticPlateSolver",
    "create_default_solver",
    "sensor_response_batch",
]
