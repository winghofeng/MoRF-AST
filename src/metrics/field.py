"""Full-field reconstruction and probabilistic scoring metrics."""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np
import torch

from .probabilistic import (
    channel_pixel_sum_count,
    coverage_flags,
    coverage_from_sorted,
    crps_ensemble,
    crps_from_sorted,
    quantiles_from_sorted,
)

RELIABILITY_LEVELS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
PEAK_CHANNELS = (0, 4, 5, 6)
MOMENT_CHANNELS = (4, 5, 6)


class ModalDecoder(Protocol):
    """Minimal modal-basis interface required by the field metrics."""

    def decode(
        self,
        coefficients: torch.Tensor,
        *,
        field_shape: tuple[int, int, int] | None = None,
    ) -> torch.Tensor: ...


def coefficients_to_standardized_fields(
    coefficients: torch.Tensor,
    basis: ModalDecoder,
    field_shape: tuple[int, int, int],
) -> torch.Tensor:
    """Decode normalized modal coefficients to source-standardized fields.

    ``coefficients`` may have any leading dimensions and must end in
    ``n_modes``. The returned tensor preserves those leading dimensions and
    ends in ``field_shape = (n_channels, nx, ny)``.
    """

    return basis.decode(coefficients, field_shape=field_shape)


def normalized_rmse_by_channel(
    prediction: torch.Tensor,
    truth: torch.Tensor,
    channel_scales: torch.Tensor,
    physical_rms: Sequence[float],
    spatial_mask: torch.Tensor,
) -> list[float]:
    r"""Return per-channel field NRMSE as percent of physical RMS response.

    ``prediction`` and ``truth`` have shape ``(events, channels, nx, ny)`` in
    source-standardized units. For channel :math:`j`, the reported value is
    ``100 * RMSE_j / physical_rms[j]`` after restoring physical units with
    ``channel_scales[j]``. Only pixels selected by the two-dimensional
    ``spatial_mask`` contribute; the bridge task uses this boundary to exclude
    observed sensor locations from reconstruction scores.
    """

    values = []
    for channel in range(prediction.shape[1]):
        predicted_physical = prediction[:, channel] * channel_scales[channel]
        truth_physical = truth[:, channel] * channel_scales[channel]
        rmse = float(
            ((predicted_physical - truth_physical) ** 2)[:, spatial_mask]
            .mean()
            .sqrt()
        )
        values.append(100.0 * rmse / physical_rms[channel])
    return values


def peak_displacement_bias_mm(
    prediction: torch.Tensor,
    truth: torch.Tensor,
    displacement_scale: torch.Tensor | float,
) -> float:
    """Return mean eventwise bias of the maximum displacement, in millimetres.

    ``prediction`` and ``truth`` are standardized fields with shape
    ``(events, n_fields, nx, ny)``. ``displacement_scale`` converts channel zero back
    to metres.  For each event the spatial maximum is taken before computing
    ``mean(max(prediction) - max(truth)) * 1000``; this is a signed maximum,
    not an absolute peak.
    """

    predicted = (prediction[:, 0] * displacement_scale).reshape(len(prediction), -1)
    actual = (truth[:, 0] * displacement_scale).reshape(len(truth), -1)
    return float((predicted.amax(1) - actual.amax(1)).mean() * 1000.0)


def peak_displacement_metrics(
    ensemble: torch.Tensor,
    truth: torch.Tensor,
    displacement_scale: torch.Tensor | float,
) -> dict[str, float | None]:
    """Score an ensemble of eventwise maximum displacements in millimetres.

    ``ensemble`` has shape ``(events, n_samples)`` and is already expressed in
    millimetres. ``truth`` has shape ``(events, n_fields, nx, ny)`` in standardized
    field units; channel zero is converted to metres and then millimetres.
    The returned mapping contains the mean true peak and ensemble-mean bias.
    Fair-ensemble CRPS and central 50/90 percent coverage are evaluated only
    when at least two samples are available; deterministic inputs return
    ``None`` for those probabilistic entries.
    """

    event_count, _ = ensemble.shape
    actual = (truth[:, 0] * displacement_scale).reshape(event_count, -1).amax(-1)
    actual = actual * 1000.0
    true_peak = float(actual.mean())
    bias = float((ensemble.mean(1) - actual).mean())
    if ensemble.shape[1] > 1:
        coverage = coverage_flags(ensemble, actual, (0.5, 0.9))
        return {
            "true": true_peak,
            "crps": float(crps_ensemble(ensemble, actual).mean()),
            "cov50": float(coverage[0.5].float().mean()),
            "cov90": float(coverage[0.9].float().mean()),
            "bias": bias,
        }
    return {
        "true": true_peak,
        "crps": None,
        "cov50": None,
        "cov90": None,
        "bias": bias,
    }


def _true_peak(
    truth: torch.Tensor, channel_scales: torch.Tensor, channel: int
) -> torch.Tensor:
    field = (truth[:, channel] * channel_scales[channel]).reshape(len(truth), -1)
    return field.amax(-1) * 1000.0 if channel == 0 else field.abs().amax(-1)


def peak_metrics_by_channel(
    ensembles: torch.Tensor,
    truth: torch.Tensor,
    channel_scales: torch.Tensor,
    channels: Sequence[int],
    field_names: Sequence[str],
) -> dict[str, dict[str, float | None]]:
    """Compute eventwise peak scores for selected physical response channels.

    ``ensembles`` has shape ``(events, n_samples, len(channels))`` and contains
    physical peak values. ``truth`` has shape ``(events, n_fields, nx, ny)`` in
    source-standardized units. Channel zero uses the signed spatial maximum
    and is reported in millimetres; all other channels use the maximum absolute
    response in their native physical units. With one sample, probabilistic
    CRPS and coverage entries are returned as ``None``.
    """

    output: dict[str, dict[str, float | None]] = {}
    for position, channel in enumerate(channels):
        ensemble = ensembles[:, :, position]
        actual = _true_peak(truth, channel_scales, channel)
        actual_mean = float(actual.mean())
        bias = float((ensemble.mean(1) - actual).mean())
        metrics: dict[str, float | None] = {
            "true": actual_mean,
            "bias": bias,
            "rel_bias": 100.0 * bias / actual_mean if actual_mean != 0 else float("nan"),
        }
        if ensemble.shape[1] > 1:
            coverage = coverage_flags(ensemble, actual, (0.5, 0.9))
            metrics.update(
                crps=float(crps_ensemble(ensemble, actual).mean()),
                cov50=float(coverage[0.5].float().mean()),
                cov90=float(coverage[0.9].float().mean()),
            )
        else:
            metrics.update(crps=None, cov50=None, cov90=None)
        output[field_names[channel]] = metrics
    return output


def average_calibration_error(
    reliability_by_level: dict[float, Sequence[float]],
    channels: Sequence[int],
) -> float:
    r"""Return mean absolute central-interval calibration error.

    For nominal levels :math:`\alpha` and selected channels :math:`j`, this is
    ``mean(|coverage[alpha][j] - alpha|)``. Both coverage and the result are
    fractions in ``[0, 1]`` rather than percentages.
    """

    errors = [
        abs(reliability_by_level[level][channel] - level)
        for level in reliability_by_level
        for channel in channels
    ]
    return float(sum(errors) / len(errors))


def reconstruct_and_score(
    coefficients: torch.Tensor,
    basis: ModalDecoder,
    standardized_truth: torch.Tensor,
    physical_rms: Sequence[float],
    channel_scales: torch.Tensor,
    spatial_mask: torch.Tensor,
    chunk_size: int,
    *,
    field_shape: tuple[int, int, int],
    field_names: Sequence[str],
    include_pit: bool = False,
    pit_bins: int = 20,
) -> dict:
    """Decode a modal posterior in chunks and accumulate fieldwise scores.

    ``coefficients`` has shape ``(events, n_samples, n_modes)`` and
    ``standardized_truth`` has shape ``(events, *field_shape)``. CRPS,
    interval coverage, widths, and reliability are accumulated only over the
    Boolean ``spatial_mask``; posterior means and eventwise peaks retain every
    grid point. ``chunk_size`` limits decoded field memory without changing
    the resulting sums. A single-sample input is treated as deterministic and
    returns ``None`` for probabilistic scores.
    """

    device = coefficients.device
    event_count, ensemble_size = coefficients.shape[:2]
    channel_count = len(field_names)
    if tuple(standardized_truth.shape[1:]) != field_shape:
        raise ValueError(
            f"standardized_truth must have shape [events, {field_shape}], "
            f"got {tuple(standardized_truth.shape)}"
        )
    if channel_count != field_shape[0]:
        raise ValueError("field_names must contain one name per response channel")
    probabilistic = ensemble_size > 1
    rms = torch.as_tensor(physical_rms, device=device, dtype=torch.float64)
    ensemble_mean = torch.empty(
        event_count, *field_shape, device=device, dtype=torch.float64
    )
    displacement_peaks = torch.empty(
        event_count, ensemble_size, device=device, dtype=torch.float64
    )
    channel_peaks = torch.empty(
        event_count,
        ensemble_size,
        len(PEAK_CHANNELS),
        device=device,
        dtype=torch.float64,
    )
    crps_sum = torch.zeros(channel_count, device=device, dtype=torch.float64)
    coverage_sum = {
        level: torch.zeros(channel_count, device=device, dtype=torch.float64)
        for level in (0.5, 0.9)
    }
    width_sum = {
        level: torch.zeros(channel_count, device=device, dtype=torch.float64)
        for level in (0.5, 0.9)
    }
    point_count = 0
    reliability_sum = {level: 0.0 for level in RELIABILITY_LEVELS}
    channel_reliability_sum = {
        level: torch.zeros(channel_count, device=device, dtype=torch.float64)
        for level in RELIABILITY_LEVELS
    }
    reliability_count = 0
    pit_histogram = (
        torch.zeros(channel_count, pit_bins, device=device, dtype=torch.float64)
        if probabilistic and include_pit
        else None
    )

    for start in range(0, event_count, chunk_size):
        stop = start + chunk_size
        fields = coefficients_to_standardized_fields(
            coefficients[start:stop], basis, field_shape
        )
        truth = standardized_truth[start:stop]
        ensemble_mean[start:stop] = fields.mean(dim=1)
        displacement_peaks[start:stop] = (
            (fields[:, :, 0] * channel_scales[0])
            .reshape(fields.shape[0], ensemble_size, -1)
            .amax(-1)
            * 1000.0
        )
        for peak_index, channel in enumerate(PEAK_CHANNELS):
            physical = (fields[:, :, channel] * channel_scales[channel]).reshape(
                fields.shape[0], ensemble_size, -1
            )
            channel_peaks[start:stop, :, peak_index] = (
                physical.amax(-1) * 1000.0
                if channel == 0
                else physical.abs().amax(-1)
            )
        if not probabilistic:
            del fields
            continue

        sorted_fields = fields.sort(dim=1).values
        del fields
        crps = crps_from_sorted(sorted_fields, truth)
        channel_sum, added_count = channel_pixel_sum_count(crps, spatial_mask)
        crps_sum += channel_sum
        coverage = coverage_from_sorted(sorted_fields, truth, (0.5, 0.9))
        interval_quantiles = quantiles_from_sorted(sorted_fields, (0.05, 0.25, 0.75, 0.95))
        for level in (0.5, 0.9):
            channel_sum, _ = channel_pixel_sum_count(coverage[level], spatial_mask)
            coverage_sum[level] += channel_sum
            lower, upper = (0.25, 0.75) if level == 0.5 else (0.05, 0.95)
            channel_sum, _ = channel_pixel_sum_count(
                interval_quantiles[upper] - interval_quantiles[lower], spatial_mask
            )
            width_sum[level] += channel_sum
        point_count += added_count

        displacement_coverage = coverage_from_sorted(
            sorted_fields[:, :, 0], truth[:, 0], RELIABILITY_LEVELS
        )
        for level in RELIABILITY_LEVELS:
            reliability_sum[level] += float(
                displacement_coverage[level].float()[:, spatial_mask].sum()
            )
        reliability_count += sorted_fields.shape[0] * int(spatial_mask.sum())
        all_coverage = coverage_from_sorted(
            sorted_fields, truth, RELIABILITY_LEVELS
        )
        for level in RELIABILITY_LEVELS:
            channel_sum, _ = channel_pixel_sum_count(
                all_coverage[level], spatial_mask
            )
            channel_reliability_sum[level] += channel_sum
        if pit_histogram is not None:
            rank = (
                (sorted_fields < truth.unsqueeze(1)).sum(dim=1).to(torch.float64)
                / ensemble_size
            )
            for channel in range(channel_count):
                values = rank[:, channel][:, spatial_mask].reshape(-1)
                bins = (values * pit_bins).clamp(max=pit_bins - 1).long()
                pit_histogram[channel] += torch.bincount(
                    bins, minlength=pit_bins
                ).to(torch.float64)
        del crps, coverage, displacement_coverage, all_coverage, sorted_fields

    output = {
        "mean": ensemble_mean,
        "displacement_peaks": displacement_peaks,
        "channel_peaks": channel_peaks,
        "peak_channels": PEAK_CHANNELS,
    }
    if probabilistic:
        output.update(
            ncrps=(100.0 * (crps_sum / point_count) * channel_scales / rms).tolist(),
            cov50=(coverage_sum[0.5] / point_count).tolist(),
            cov90=(coverage_sum[0.9] / point_count).tolist(),
            width50=(
                100.0 * (width_sum[0.5] / point_count) * channel_scales / rms
            ).tolist(),
            width90=(
                100.0 * (width_sum[0.9] / point_count) * channel_scales / rms
            ).tolist(),
            reliability={
                level: reliability_sum[level] / reliability_count
                for level in RELIABILITY_LEVELS
            },
            channel_reliability={
                level: (channel_reliability_sum[level] / point_count).tolist()
                for level in RELIABILITY_LEVELS
            },
        )
        if pit_histogram is not None:
            output["pit_histogram"] = pit_histogram.cpu().tolist()
            output["pit_bins"] = pit_bins
    else:
        output.update(
            ncrps=None,
            cov50=None,
            cov90=None,
            width50=None,
            width90=None,
            reliability=None,
            channel_reliability=None,
        )
    return output


def evaluate_coefficients(
    problem,
    physical_truth: np.ndarray,
    coefficients: torch.Tensor,
    *,
    chunk_size: int,
    spatial_mask: torch.Tensor | None = None,
) -> dict:
    """Evaluate modal posterior samples against held-out physical fields.

    ``physical_truth`` has shape ``(events, 7, 128, 128)`` in native response
    units and ``coefficients`` has shape ``(events, n_samples, n_modes)``.
    Decoding and probabilistic accumulation occur in source-standardized space;
    channel scales restore physical units for NRMSE and peak summaries. Unless
    overridden, the problem's scoring mask excludes observed sensor locations.
    """

    truth = problem.flatten_fields(physical_truth).reshape(
        len(physical_truth), *problem.field_shape
    )
    physical_rms = [
        float(np.sqrt((physical_truth[:, channel] ** 2).mean()))
        for channel in range(len(problem.field_names))
    ]
    mask = problem.scoring_mask if spatial_mask is None else spatial_mask
    scores = reconstruct_and_score(
        coefficients.to(problem.device),
        problem.source_basis,
        truth,
        physical_rms,
        problem.channel_scales_tensor,
        mask,
        chunk_size,
        field_shape=problem.field_shape,
        field_names=problem.field_names,
    )
    result = {
        "nrmse": normalized_rmse_by_channel(
            scores["mean"],
            truth,
            problem.channel_scales_tensor,
            physical_rms,
            mask,
        ),
        "peaks": peak_metrics_by_channel(
            scores["channel_peaks"],
            truth,
            problem.channel_scales_tensor,
            scores["peak_channels"],
            problem.field_names,
        ),
        "ncrps": scores["ncrps"],
        "cov50": scores["cov50"],
        "cov90": scores["cov90"],
        "width50": scores["width50"],
        "width90": scores["width90"],
        "rel": scores["reliability"],
        "rel_ch": scores["channel_reliability"],
    }
    peak = peak_displacement_metrics(
        scores["displacement_peaks"], truth, problem.channel_scales_tensor[0]
    )
    peak["mean_bias"] = peak_displacement_bias_mm(
        scores["mean"], truth, problem.channel_scales_tensor[0]
    )
    result["peak"] = peak
    if problem.device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def summarize_moment_channels(result: dict) -> dict[str, float]:
    """Aggregate the three bending/twisting-moment channels for tables."""

    values = {
        "Mstar": float(np.mean([result["nrmse"][i] for i in MOMENT_CHANNELS])),
        "nCRPS_M": float(np.mean([result["ncrps"][i] for i in MOMENT_CHANNELS])),
        "Cov50_M": float(np.mean([result["cov50"][i] for i in MOMENT_CHANNELS])),
        "Cov90_M": float(np.mean([result["cov90"][i] for i in MOMENT_CHANNELS])),
        "W50_M": float(np.mean([result["width50"][i] for i in MOMENT_CHANNELS])),
        "W90_M": float(np.mean([result["width90"][i] for i in MOMENT_CHANNELS])),
        "ACE_M": average_calibration_error(result["rel_ch"], MOMENT_CHANNELS),
    }
    if not all(np.isfinite(value) for value in values.values()):
        raise FloatingPointError(f"non-finite aggregate metrics: {values}")
    return values


__all__ = [
    "MOMENT_CHANNELS",
    "PEAK_CHANNELS",
    "RELIABILITY_LEVELS",
    "average_calibration_error",
    "coefficients_to_standardized_fields",
    "evaluate_coefficients",
    "normalized_rmse_by_channel",
    "peak_displacement_bias_mm",
    "peak_displacement_metrics",
    "peak_metrics_by_channel",
    "reconstruct_and_score",
    "summarize_moment_channels",
]
