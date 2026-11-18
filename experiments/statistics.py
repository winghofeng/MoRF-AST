from __future__ import annotations

import math

import numpy as np
import torch

from metrics.field import MOMENT_CHANNELS, RELIABILITY_LEVELS
from metrics.probabilistic import coverage_from_sorted

GRID_SIZE = 128
DTYPE = torch.float64


def prepare(signal, noise):
    e, u = np.linalg.eigh((noise + noise.T) / 2)
    if e.min() <= 0:
        raise ValueError("Physical observation covariance must be positive definite")
    inverse_half = (u * e**-0.5) @ u.T
    whitened = inverse_half @ signal @ inverse_half
    values, vectors = np.linalg.eigh((whitened + whitened.T) / 2)
    return {"eigenvalues": values.clip(0), "projection": vectors.T @ inverse_half}


def fit_squares(squares, prepared, grid_size=1000):
    """Fit the Gaussian variance scale from projected second moments."""
    squares = np.atleast_2d(squares)
    grid = torch.logspace(-3, 2, grid_size, dtype=torch.float64).numpy()
    denominator = 1 + grid[:, None] * prepared["eigenvalues"][None]

    result = np.empty(len(squares))
    for start in range(0, len(squares), 128):
        objective = squares[start : start + 128] @ (1 / denominator).T + np.log(
            denominator
        ).sum(1)
        result[start : start + 128] = grid[objective.argmin(1)]
    return result


def activation(alpha, tau):
    return np.abs(np.log(np.asarray(alpha))) > np.log(tau)


def scalar_clean_control(clean, mean, noise, scale):
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Positive variance scale required")
    return mean + np.sqrt(scale) * (clean - mean) + noise


def observable_moments(y, mean, signal, noise, alpha):
    delta = y.mean(0) - mean
    centered = y - y.mean(0)
    covariance = centered.T @ centered / len(y)
    second = covariance + np.outer(delta, delta)
    clean_estimate = covariance - noise
    beta = max(0.0, float(np.sum(clean_estimate * signal) / np.sum(signal * signal)))
    return {
        "source_mean_displacement_rms": float(np.sqrt(np.mean(delta**2))),
        "mean_shift_second_moment_trace_fraction": float(
            delta @ delta / np.trace(second)
        ),
        "centered_shape_best_nonnegative_scale": beta,
        "centered_shape_relative_residual": float(
            np.linalg.norm(clean_estimate - beta * signal)
            / np.linalg.norm(clean_estimate)
        ),
        "centered_covariance_at_context_alpha_relative_residual": float(
            np.linalg.norm(covariance - noise - alpha * signal)
            / np.linalg.norm(covariance)
        ),
        "source_centered_second_moment_relative_residual": float(
            np.linalg.norm(second - noise - alpha * signal) / np.linalg.norm(second)
        ),
        "noisy_covariance_trace": float(np.trace(covariance)),
        "noise_subtracted_covariance_min_eigenvalue": float(
            np.linalg.eigvalsh(clean_estimate).min()
        ),
        "noise_added_to_empirical_moments": False,
    }


def wilson(successes, trials):
    if trials <= 0 or successes < 0 or successes > trials:
        raise ValueError("Valid binomial counts required")
    z = 1.959963984540054
    p = successes / trials
    denominator = 1 + z * z / trials
    center = (p + z * z / (2 * trials)) / denominator
    half = (
        z
        * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials))
        / denominator
    )
    return [
        0.0 if successes == 0 else max(0.0, center - half),
        1.0 if successes == trials else min(1.0, center + half),
    ]


def _reference_from_problem(problem):
    matrix, mean, noise = problem.observation_operator()
    matrix, mean = matrix.double().cpu().numpy(), mean.double().cpu().numpy()
    noise = np.asarray(torch.as_tensor(noise).double())
    covariance = np.diag(np.broadcast_to(noise, (len(mean),)) ** 2)
    return dict(
        matrix=matrix,
        mean=mean,
        signal=matrix @ matrix.T,
        noise=covariance,
        truncation=problem.truncation_covariance().double().cpu().numpy(),
        scales=np.asarray(problem.sensor_scales),
    )


def _clean(record, scales, k):
    values = np.asarray(record["sensor_values"], dtype=float)
    if values.ndim != 3 or values.shape[1:] != (4, 40):
        raise ValueError("Expected physical master40 channel-major sensor records")
    return (values / np.asarray(scales[:4])[None, :, None])[:, :, :k].reshape(
        len(values), 4 * k
    )


def _master_noise(seed, n, k):
    return (
        0.05 * np.random.Generator(np.random.PCG64(seed)).standard_normal((n, 4, 40))
    )[:, :, :k].reshape(n, 4 * k)


def _fit(y, mean, prepared):
    return float(
        fit_squares((((y - mean) @ prepared["projection"].T) ** 2).mean(0), prepared)[0]
    )


def moment_diagnostics(y, mean, signal, noise, alpha):
    """Compute sensor mean-shift, second-moment, and covariance-shape diagnostics."""
    delta = y.mean(0) - mean
    centered = y - y.mean(0)
    covariance = centered.T @ centered / len(y)
    second = covariance + np.outer(delta, delta)
    clean = covariance - noise
    beta = max(0.0, float(np.sum(clean * signal) / np.sum(signal * signal)))
    if np.trace(second) <= 0 or np.linalg.norm(clean) == 0:
        raise ValueError("Degenerate sensor pool cannot supply moment diagnostics")
    return {
        "f_mu": float(delta @ delta / np.trace(second)),
        "r2_v": float(
            np.linalg.norm(second - noise - alpha * signal) / np.linalg.norm(second)
        ),
        "rshape_v": float(
            np.linalg.norm(clean - beta * signal) / np.linalg.norm(clean)
        ),
    }


def complete_run_bootstrap(ids, target, rng):
    "Draw complete runs with replacement until target frames are reached."
    ids = np.asarray(ids)
    if ids.ndim != 1 or not len(ids) or target <= 0:
        raise ValueError(
            "Positive target and nonempty one-dimensional run IDs required"
        )
    unique = np.unique(ids)
    blocks = {identifier: np.flatnonzero(ids == identifier) for identifier in unique}
    selected, chosen, total = [], [], 0
    while total < target:
        identifier = unique[int(rng.integers(len(unique)))]
        block = blocks[identifier]
        selected.append(block)
        chosen.append(int(identifier))
        total += len(block)
    return np.concatenate(selected), {
        "requested_events": int(target),
        "actual_events": total,
        "drawn_blocks": len(chosen),
        "unique_original_runs": len(set(chosen)),
        "sampled_run_ids": chosen,
    }


def projection_error(raw, projected, mask):
    """Normalize masked projection RMSE by raw full-grid RMS."""
    from metrics import MOMENT_CHANNELS

    mask = np.asarray(torch.as_tensor(mask).cpu(), dtype=bool)
    squared_error = np.zeros(raw.shape[1], dtype=np.float64)
    raw_energy = np.zeros_like(squared_error)
    for start in range(0, len(raw), 16):
        actual = np.asarray(raw[start : start + 16], dtype=np.float64)
        residual = np.asarray(projected[start : start + 16], dtype=np.float64) - actual
        squared_error += np.square(residual[..., mask]).sum((0, 2))
        raw_energy += np.square(actual).sum((0, 2, 3))
    numerator = squared_error / (len(raw) * int(mask.sum()))
    denominator = raw_energy / (len(raw) * mask.size)
    if (denominator <= 0).any():
        raise ValueError("Raw full-grid RMS must be positive in every field channel")
    nrmse = 100 * np.sqrt(numerator / denominator)
    return {
        "projection_nrmse": nrmse.tolist(),
        "projection_NRMSE_M": float(nrmse[list(MOMENT_CHANNELS)].mean()),
        "normalization": "raw truth full-grid RMS; residual on frozen master40 unobserved mask",
    }


def prepare_ace(problem, physical_truth: np.ndarray) -> dict:
    "Preselect moment-channel basis rows for repeated ACE evaluation."

    basis = problem.source_basis
    mask = problem.scoring_mask.reshape(-1)
    pixels = torch.nonzero(mask, as_tuple=False).flatten()
    block = GRID_SIZE * GRID_SIZE
    field_indices = torch.cat(
        [pixels + channel * block for channel in MOMENT_CHANNELS]
    ).to(basis.modes.device)
    truth = problem.flatten_fields(physical_truth).reshape(
        len(physical_truth), 7, GRID_SIZE, GRID_SIZE
    )
    selected_truth = truth[:, list(MOMENT_CHANNELS)].reshape(
        len(truth), len(MOMENT_CHANNELS), block
    )[:, :, mask]
    return {
        "mean": basis.mean[field_indices],
        "modes": basis.modes[field_indices],
        "scale": basis.variances.sqrt(),
        "truth": selected_truth,
        "pixels": int(mask.sum()),
    }


@torch.no_grad()
def ace(coefficients: torch.Tensor, prepared: dict, chunk: int) -> float:
    events, samples, dimension = coefficients.shape
    sums = {
        level: torch.zeros(
            len(MOMENT_CHANNELS), dtype=DTYPE, device=coefficients.device
        )
        for level in RELIABILITY_LEVELS
    }
    count = 0
    for start in range(0, events, chunk):
        current = coefficients[start : start + chunk]
        flat = current.reshape(-1, dimension).to(prepared["mean"].dtype)
        fields = (
            prepared["mean"][None] + (flat * prepared["scale"]) @ prepared["modes"].T
        ).reshape(
            len(current),
            samples,
            len(MOMENT_CHANNELS),
            prepared["pixels"],
        )
        ordered = fields.sort(dim=1).values
        flags = coverage_from_sorted(
            ordered,
            prepared["truth"][start : start + len(current)],
            RELIABILITY_LEVELS,
        )
        for level in RELIABILITY_LEVELS:
            sums[level] += flags[level].to(DTYPE).sum(dim=(0, 2))
        count += len(current) * prepared["pixels"]
        del fields, ordered, flags
    coverage = {level: sums[level] / count for level in RELIABILITY_LEVELS}
    value = torch.stack(
        [abs(coverage[level] - level) for level in RELIABILITY_LEVELS]
    ).mean()
    if coefficients.device.type == "cuda":
        torch.cuda.empty_cache()
    return float(value)
