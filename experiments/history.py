from __future__ import annotations

import math

import numpy as np
import torch

from morf import AdaptationFit, ScaleTransportAdapter


def select_pooled(timestamps_s, available, t_query):
    return np.asarray(available, dtype=bool) & (
        np.asarray(timestamps_s) <= float(t_query) + 1e-6
    )


def query_endpoint(
    timestamps_s: np.ndarray,
    available: np.ndarray,
    state_code: np.ndarray,
    episode_id: np.ndarray,
    stable: np.ndarray,
    target_code: int,
) -> tuple[float, int]:
    "Return the final stable episode's last stable timestamp for one evaluation state."

    eligible = sorted(
        set(
            int(value)
            for value in episode_id[(state_code == int(target_code)) & stable]
        )
    )
    if not eligible:
        raise ValueError("The target state has no stable episode.")
    episode = eligible[-1]
    mask = (episode_id == episode) & stable
    if not bool((mask & available).any()):
        raise ValueError("The target episode has no available stable observation.")
    return float(np.max(timestamps_s[mask])), episode


def rolling_weights(
    timestamps_s: np.ndarray,
    selected: np.ndarray,
    t_query: float,
    half_life_s: float,
) -> np.ndarray:
    "Assign exponential half-life weights to a causal selection."

    if not math.isfinite(half_life_s) or half_life_s <= 0.0:
        raise ValueError("The rolling half-life must be finite and positive.")
    times = np.asarray(timestamps_s, dtype=np.float64)
    selected = np.asarray(selected, dtype=bool)
    age = float(t_query) - times[selected]
    if bool((age < -1e-6).any()):
        raise RuntimeError("The rolling selector included a future observation.")
    weights = np.power(0.5, np.maximum(age, 0.0) / float(half_life_s))
    if not np.isfinite(weights).all() or bool((weights <= 0.0).any()):
        raise RuntimeError("The rolling weights must be finite and positive.")
    return weights


def selection_for_arm(
    arm: str,
    *,
    timestamps_s: np.ndarray,
    available: np.ndarray,
    t_query: float,
    state_code: np.ndarray | None = None,
    stable: np.ndarray | None = None,
    target_code: int | None = None,
) -> np.ndarray:
    "Construct the causal mask for one labelled recurrent baseline."

    causal = select_pooled(timestamps_s, available, t_query)
    if arm in {"pooled", "rolling"}:
        selected = causal
    elif arm == "state_labelled":
        if state_code is None or stable is None or target_code is None:
            raise ValueError("State-labelled selection requires the schedule arrays.")
        selected = (
            causal
            & np.asarray(stable, dtype=bool)
            & (np.asarray(state_code) == int(target_code))
        )
    else:
        raise ValueError(f"Unknown recurrent arm: {arm!r}")
    if int(selected.sum()) < 5:
        raise ValueError(f"The recurrent arm {arm!r} has too few observations.")
    if bool((np.asarray(timestamps_s)[selected] > float(t_query) + 1e-6).any()):
        raise RuntimeError("A recurrent selector included a future observation.")
    return selected


@torch.no_grad()
def fit_weighted_final(
    adapter: ScaleTransportAdapter,
    observations: torch.Tensor,
    weights: torch.Tensor,
) -> tuple[AdaptationFit, dict[str, float]]:
    "Fit the core adapter and report effective context-size diagnostics."

    weights = torch.as_tensor(
        weights,
        device=observations.device,
        dtype=torch.float64,
    ).reshape(-1)
    if len(observations) == 0 or weights.shape != (len(observations),):
        raise ValueError("weights must match a nonempty observation set")
    if not torch.isfinite(weights).all() or (weights <= 0.0).any():
        raise ValueError("weights must be finite and positive")

    fit = adapter.fit_weighted(observations, weights)
    normalized = weights / weights.sum()
    return fit, {
        "n_eff": float(normalized.square().sum().reciprocal()),
        "weight_min": float(weights.min()),
        "weight_max": float(weights.max()),
    }
