"""Neural velocity field used by the residual flow."""

from __future__ import annotations

import math

import torch
from torch import nn


def timestep_embedding(
    time: torch.Tensor, dimension: int, max_period: float = 10_000.0
) -> torch.Tensor:
    """Create a sinusoidal time embedding."""

    half = dimension // 2
    frequencies = torch.exp(
        -math.log(max_period)
        * torch.arange(half, device=time.device, dtype=torch.float32)
        / half
    )
    arguments = time.float()[:, None] * frequencies[None]
    embedding = torch.cat([torch.cos(arguments), torch.sin(arguments)], dim=-1)
    if dimension % 2:
        embedding = torch.cat(
            [embedding, torch.zeros_like(embedding[:, :1])], dim=-1
        )
    return embedding


def _zero_module(module: nn.Module) -> nn.Module:
    for parameter in module.parameters():
        nn.init.zeros_(parameter)
    return module


class _Modulation(nn.Module):
    def __init__(self, embedding_dimension: int, width: int) -> None:
        super().__init__()
        self.lin = nn.Linear(embedding_dimension, 2 * width)
        _zero_module(self.lin)

    def forward(self, embedding: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale, bias = self.lin(embedding).chunk(2, dim=-1)
        return scale, bias


class _ResidualBlock(nn.Module):
    def __init__(self, width: int, time_dimension: int, condition_dimension: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width, elementwise_affine=False)
        self.ada = _Modulation(time_dimension, width)
        self.film = _Modulation(condition_dimension, width)
        self.fc1 = nn.Linear(width, width)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(width, width)
        self.gate = nn.Linear(time_dimension, width)
        _zero_module(self.gate)

    def forward(
        self,
        state: torch.Tensor,
        time_embedding: torch.Tensor,
        condition_embedding: torch.Tensor,
    ) -> torch.Tensor:
        time_scale, time_bias = self.ada(time_embedding)
        condition_scale, condition_bias = self.film(condition_embedding)
        hidden = self.norm(state)
        hidden = hidden * (1 + time_scale) + time_bias
        hidden = hidden * (1 + condition_scale) + condition_bias
        hidden = self.fc2(self.act(self.fc1(hidden)))
        return state + self.gate(time_embedding) * hidden


class AdaLNMLP(nn.Module):
    """Adaptive-layer-normalized MLP velocity field."""

    def __init__(
        self,
        dimension: int = 32,
        condition_dimension: int = 9,
        width: int = 128,
        depth: int = 4,
        time_embedding_dimension: int = 128,
        condition_embedding_dimension: int = 128,
    ) -> None:
        super().__init__()
        self.dim = int(dimension)
        self.t_emb_dim = int(time_embedding_dimension)
        self.in_proj = nn.Linear(self.dim, width)
        self.t_mlp = nn.Sequential(
            nn.Linear(self.t_emb_dim, self.t_emb_dim),
            nn.SiLU(),
            nn.Linear(self.t_emb_dim, self.t_emb_dim),
        )
        self.y_mlp = nn.Sequential(
            nn.Linear(condition_dimension, condition_embedding_dimension),
            nn.SiLU(),
            nn.Linear(condition_embedding_dimension, condition_embedding_dimension),
            nn.SiLU(),
            nn.Linear(condition_embedding_dimension, condition_embedding_dimension),
        )
        self.blocks = nn.ModuleList(
            [
                _ResidualBlock(
                    width,
                    self.t_emb_dim,
                    condition_embedding_dimension,
                )
                for _ in range(depth)
            ]
        )
        self.out_norm = nn.LayerNorm(width, elementwise_affine=False)
        self.out_ada = _Modulation(self.t_emb_dim, width)
        self.out_proj = nn.Linear(width, self.dim)
        _zero_module(self.out_proj)

    def forward(
        self, time: float | torch.Tensor, state: torch.Tensor, condition: torch.Tensor
    ) -> torch.Tensor:
        if not torch.is_tensor(time):
            time = torch.full(
                (state.shape[0],),
                float(time),
                device=state.device,
                dtype=state.dtype,
            )
        elif time.ndim == 0:
            time = time.expand(state.shape[0])
        time_embedding = self.t_mlp(
            timestep_embedding(time, self.t_emb_dim)
        )
        condition_embedding = self.y_mlp(condition)
        hidden = self.in_proj(state)
        for block in self.blocks:
            hidden = block(hidden, time_embedding, condition_embedding)
        scale, bias = self.out_ada(time_embedding)
        hidden = self.out_norm(hidden) * (1 + scale) + bias
        return self.out_proj(hidden)
