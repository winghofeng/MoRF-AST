"Empirical posterior scores."

from __future__ import annotations

import numpy as np
import torch

from metrics.field import MOMENT_CHANNELS, RELIABILITY_LEVELS

STAT_FIELDS = (
    "mse",
    "truth_energy",
    "crps",
    "width50",
    "width90",
    "interval90",
    "coverage",
)


def field_summaries(
    stats: dict, weights: np.ndarray | None = None
) -> tuple[dict, dict]:
    "Recompute nonlinear RMS and ACE after each event/run resample."
    if weights is None:
        weights = np.ones(len(stats["mse"]), dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.sum() <= 0:
        raise ValueError("Positive resample size required")

    def average(name):
        return np.tensordot(weights / weights.sum(), stats[name], axes=(0, 0))

    rms = np.sqrt(average("truth_energy"))
    if np.any(rms <= 0):
        raise ValueError("Nonzero physical channel RMS required")
    reliability = average("coverage")
    levels = list(RELIABILITY_LEVELS)
    result = {
        "nrmse": (100 * np.sqrt(average("mse")) / rms).tolist(),
        "ncrps": (100 * average("crps") / rms).tolist(),
        "cov50": reliability[levels.index(0.5)].tolist(),
        "cov90": reliability[levels.index(0.9)].tolist(),
        "width50": (100 * average("width50") / rms).tolist(),
        "width90": (100 * average("width90") / rms).tolist(),
        "interval90": (100 * average("interval90") / rms).tolist(),
        "rel": {level: float(reliability[i, 0]) for i, level in enumerate(levels)},
        "rel_ch": {level: reliability[i].tolist() for i, level in enumerate(levels)},
    }
    selected = list(MOMENT_CHANNELS)
    summary = {
        name: float(np.asarray(result[key])[selected].mean())
        for name, key in (
            ("Mstar", "nrmse"),
            ("nCRPS_M", "ncrps"),
            ("Cov50_M", "cov50"),
            ("Cov90_M", "cov90"),
            ("W50_M", "width50"),
            ("W90_M", "width90"),
            ("IS90_M", "interval90"),
        )
    }
    summary["ACE_M"] = float(
        np.abs(reliability[:, selected] - np.asarray(levels)[:, None]).mean()
    )
    summary["Cov90_bias_M"] = summary["Cov90_M"] - 0.9
    if not all(np.isfinite(v) for v in summary.values()):
        raise FloatingPointError("Nonfinite metric")
    return summary, result


def empirical_crps_from_sorted(
    ordered: torch.Tensor, truth: torch.Tensor
) -> torch.Tensor:
    "CRPS of the equally weighted empirical distribution, along axis 1."
    if (
        ordered.ndim < 2
        or ordered.shape[1] < 1
        or truth.shape != ordered.shape[:1] + ordered.shape[2:]
    ):
        raise ValueError("Expected samples [events, draws, ...] and matching truth")
    count = ordered.shape[1]
    ranks = (
        2 * torch.arange(count, dtype=ordered.dtype, device=ordered.device) - count + 1
    )
    ranks = ranks.reshape(1, count, *([1] * (ordered.ndim - 2)))
    return (ordered - truth.unsqueeze(1)).abs().mean(1) - (ordered * ranks).sum(
        1
    ) / count**2


def empirical_variogram_score(
    samples: torch.Tensor, truth: torch.Tensor, *, pair_chunk_size: int = 1024
) -> torch.Tensor:
    "p=1/2 variogram score, equal unordered pairs, separately for each field."
    if (
        samples.ndim != 4
        or samples.shape[1] < 1
        or samples.shape[-1] < 2
        or truth.shape != samples.shape[:1] + samples.shape[2:]
    ):
        raise ValueError("Expected at least two locations and matching field truth")
    if pair_chunk_size < 1:
        raise ValueError("pair_chunk_size must be positive")
    left, right = torch.triu_indices(
        samples.shape[-1], samples.shape[-1], 1, device=samples.device
    )
    result = torch.zeros_like(truth[..., 0])
    for start in range(0, len(left), pair_chunk_size):
        a, b = (
            left[start : start + pair_chunk_size],
            right[start : start + pair_chunk_size],
        )
        predicted = (samples[..., a] - samples[..., b]).abs().sqrt().mean(1)
        actual = (truth[..., a] - truth[..., b]).abs().sqrt()
        result += (predicted - actual).square().sum(-1)
    return result / len(left)


class MaskedFieldEnergy:
    "Exact raw-field empirical ES using the masked decoder Gram matrix."

    def __init__(self, loading: torch.Tensor, offset: torch.Tensor):
        if loading.ndim != 2 or offset.shape != (len(loading),) or len(loading) < 1:
            raise ValueError(
                "Expected decoder loading [field dofs,modes] and matching offset"
            )
        self.loading = loading.to(torch.float64)
        self.offset = offset.to(device=loading.device, dtype=torch.float64)
        self.gram = self.loading.T @ self.loading / len(loading)
        self.gram = (self.gram + self.gram.T) / 2

    def score(
        self, coefficients: torch.Tensor, raw_standardized_truth: torch.Tensor
    ) -> torch.Tensor:
        c = coefficients.to(self.loading)
        if c.ndim != 3 or c.shape[-1] != self.loading.shape[1] or c.shape[1] < 1:
            raise ValueError("Coefficients must be [events,draws,modes]")
        if raw_standardized_truth.shape != (len(c), len(self.loading)):
            raise ValueError(
                "Raw truth must include every masked field degree of freedom"
            )
        residual = raw_standardized_truth.to(self.loading) - self.offset
        cross_truth = residual @ self.loading / len(self.loading)
        truth_norm = residual.square().mean(-1)
        coloured = c @ self.gram
        norms = (coloured * c).sum(-1)
        square_error = (
            norms - 2 * torch.einsum("bmd,bd->bm", c, cross_truth) + truth_norm[:, None]
        )
        pair_squares = (
            norms[:, :, None] + norms[:, None, :] - 2 * coloured @ c.transpose(1, 2)
        )

        pair_squares.diagonal(dim1=-2, dim2=-1).zero_()
        return (
            square_error.clamp_min(0).sqrt().mean(1)
            - pair_squares.clamp_min(0).sqrt().mean((1, 2)) / 2
        )


def summaries(stats: dict, weights: np.ndarray | None = None) -> tuple[dict, dict]:
    "Aggregate field metrics, empirical ES, and equal-field VS."
    summary, metrics = field_summaries(stats, weights)
    w = (
        np.ones(len(stats["mse"]), dtype=np.float64)
        if weights is None
        else np.asarray(weights, dtype=np.float64)
    )
    if (
        w.shape != (len(stats["mse"]),)
        or not np.isfinite(w).all()
        or np.any(w < 0)
        or w.sum() <= 0
    ):
        raise ValueError(
            "Nonnegative finite per-event weights with positive sum required"
        )
    w = w / w.sum()
    energy = float(w @ np.asarray(stats["energy_score"]))
    variogram = w @ np.asarray(stats["variogram"])
    summary.update(
        ES=energy,
        VS=float(variogram.mean()),
        VS_M=float(variogram[list(MOMENT_CHANNELS)].mean()),
    )
    metrics.update(
        energy_score=energy,
        variogram=variogram.tolist(),
        score_estimator="empirical_M_squared",
    )
    return summary, metrics


class FieldScorer:
    """Score posterior fields using fixed spatial points and source units."""

    def __init__(self, problem, definition: dict):
        self.problem, self.definition = problem, definition
        self.shape = tuple(problem.field_shape)
        self.device = problem.source_basis.mean.device
        if (
            definition.get("schema_version") != 1
            or tuple(definition["field_shape"]) != self.shape
        ):
            raise ValueError("Scoring definition has a different schema or field shape")
        if definition["field_names"] != list(problem.field_names):
            raise ValueError("Field order changed")
        self.scales = torch.as_tensor(
            definition["source_field_scales"], dtype=torch.float64, device=self.device
        )
        model_scales = torch.as_tensor(
            problem.channel_scales, dtype=torch.float64, device=self.device
        )
        if not torch.isfinite(self.scales).all() or torch.any(self.scales <= 0):
            raise ValueError("Scoring scales must be finite and positive")
        if self.shape[0] != 7:
            raise ValueError("Seven response fields required")
        self.pixels = torch.as_tensor(
            definition["scoring_pixel_indices"], dtype=torch.long, device=self.device
        )
        self.vs_pixels = torch.as_tensor(
            definition["variogram"]["pixel_indices"],
            dtype=torch.long,
            device=self.device,
        )
        if (
            len(self.pixels) < 1
            or self.pixels.unique().numel() != len(self.pixels)
            or int(self.pixels.min()) < 0
            or int(self.pixels.max()) >= self.shape[1] * self.shape[2]
        ):
            raise ValueError("Invalid scoring pixel indices")
        if (
            len(self.vs_pixels) < 2
            or self.vs_pixels.unique().numel() != len(self.vs_pixels)
            or not torch.isin(self.vs_pixels, self.pixels).all()
        ):
            raise ValueError(
                "Variogram locations must be distinct unobserved scoring points"
            )
        if definition["variogram"]["p"] != 0.5:
            raise ValueError("Variogram exponent must be one half")
        basis = problem.source_basis
        ratio = (model_scales / self.scales).repeat_interleave(
            self.shape[1] * self.shape[2]
        )
        self.loading = (
            basis.modes.to(torch.float64)
            * basis.variances.to(torch.float64).sqrt()
            * ratio[:, None]
        )
        self.offset = basis.mean.to(torch.float64) * ratio
        self.energy = MaskedFieldEnergy(
            self.loading[self._dofs(self.pixels)], self.offset[self._dofs(self.pixels)]
        )

    def _dofs(self, pixels):
        return (
            torch.arange(7, device=self.device)[:, None]
            * (self.shape[1] * self.shape[2])
            + pixels
        ).reshape(-1)

    @torch.no_grad()
    def score(
        self,
        raw: np.ndarray,
        coefficients: torch.Tensor,
        *,
        chunk_size: int = 1,
        pixel_chunk_size: int = 2048,
        pair_chunk_size: int = 1024,
    ) -> tuple[dict, dict, dict]:
        "Return summaries and per-event scores."
        if (
            coefficients.ndim != 3
            or len(coefficients) != len(raw)
            or len(raw) < 1
            or coefficients.shape[1] < 2
            or coefficients.shape[2] != self.loading.shape[1]
        ):
            raise ValueError(
                "At least two posterior samples per event in the frozen modal basis required"
            )
        if (
            tuple(raw.shape[1:]) != self.shape
            or min(chunk_size, pixel_chunk_size, pair_chunk_size) < 1
        ):
            raise ValueError("Physical truth shape or scoring chunk size is invalid")
        if not torch.isfinite(coefficients).all():
            raise ValueError("Posterior contains nonfinite values")
        n, m = coefficients.shape[:2]
        levels = tuple(float(level) for level in RELIABILITY_LEVELS)

        stats = {
            name: torch.zeros((n, 7), dtype=torch.float64, device=self.device)
            for name in STAT_FIELDS
            if name != "coverage"
        }
        stats["coverage"] = torch.zeros(
            (n, len(levels), 7), dtype=torch.float64, device=self.device
        )
        stats["energy_score"] = torch.empty(n, dtype=torch.float64, device=self.device)
        stats["variogram"] = torch.empty(
            (n, 7), dtype=torch.float64, device=self.device
        )
        probabilities = sorted(
            {round((1 - level) / 2, 12) for level in levels}
            | {round((1 + level) / 2, 12) for level in levels}
        )
        ranks = [probability * (m - 1) for probability in probabilities]
        lo_indices = torch.tensor([int(rank) for rank in ranks], device=self.device)
        hi_indices = (lo_indices + 1).clamp_max(m - 1)
        lo_weights = torch.tensor(
            [1 - rank + int(rank) for rank in ranks],
            device=self.device,
            dtype=torch.float64,
        )[None, :, None, None]
        hi_weights = torch.tensor(
            [rank - int(rank) for rank in ranks],
            device=self.device,
            dtype=torch.float64,
        )[None, :, None, None]
        lower_indices = [
            probabilities.index(round((1 - level) / 2, 12)) for level in levels
        ]
        upper_indices = [
            probabilities.index(round((1 + level) / 2, 12)) for level in levels
        ]
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            c = coefficients[start:end].to(device=self.device, dtype=torch.float64)
            physical = torch.as_tensor(
                np.asarray(raw[start:end]), device=self.device, dtype=torch.float64
            ).reshape(end - start, 7, -1)
            if not torch.isfinite(physical).all():
                raise ValueError("Physical truth contains nonfinite values")
            actual = physical / self.scales[None, :, None]
            stats["truth_energy"][start:end] = physical.square().mean(-1)
            stats["energy_score"][start:end] = self.energy.score(
                c, actual[..., self.pixels].reshape(end - start, -1)
            )
            vdofs = self._dofs(self.vs_pixels)
            vs_fields = (c @ self.loading[vdofs].T + self.offset[vdofs]).reshape(
                end - start, m, 7, len(self.vs_pixels)
            )
            stats["variogram"][start:end] = empirical_variogram_score(
                vs_fields, actual[..., self.vs_pixels], pair_chunk_size=pair_chunk_size
            )
            del vs_fields
            for position in range(0, len(self.pixels), pixel_chunk_size):
                pixels = self.pixels[position : position + pixel_chunk_size]
                dofs = self._dofs(pixels)
                fields = (c @ self.loading[dofs].T + self.offset[dofs]).reshape(
                    end - start, m, 7, len(pixels)
                )
                truth = actual[..., pixels]
                stats["mse"][start:end] += (fields.mean(1) - truth).square().sum(
                    -1
                ) * self.scales.square()
                ordered = fields.sort(dim=1).values
                del fields
                stats["crps"][start:end] += (
                    empirical_crps_from_sorted(ordered, truth).sum(-1) * self.scales
                )
                interpolated = (
                    ordered[:, lo_indices] * lo_weights
                    + ordered[:, hi_indices] * hi_weights
                )
                quantiles = {
                    probability: interpolated[:, index]
                    for index, probability in enumerate(probabilities)
                }
                for name, lower, upper in (
                    ("width50", 0.25, 0.75),
                    ("width90", 0.05, 0.95),
                ):
                    stats[name][start:end] += (quantiles[upper] - quantiles[lower]).sum(
                        -1
                    ) * self.scales
                lo, hi = quantiles[0.05], quantiles[0.95]
                interval = (
                    hi - lo + 20 * torch.relu(lo - truth) + 20 * torch.relu(truth - hi)
                )
                stats["interval90"][start:end] += interval.sum(-1) * self.scales
                hits = (truth[:, None] >= interpolated[:, lower_indices]) & (
                    truth[:, None] <= interpolated[:, upper_indices]
                )
                stats["coverage"][start:end] += hits.sum(-1)
                del ordered, quantiles, interpolated, hits, interval, lo, hi
        stats = {name: values.cpu().numpy() for name, values in stats.items()}
        for name in ("mse", "crps", "width50", "width90", "interval90", "coverage"):
            stats[name] /= len(self.pixels)
        summary, metrics = summaries(stats)
        metrics["posterior_samples"] = m
        return summary, metrics, stats
