"Causal two-state hidden semi-Markov weighting for recurrent adaptation."

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class HSMMConfig:
    "Numerical settings for the anonymous, two-state causal HSMM."

    n_states: int = 2
    target_bin_seconds: float = 60.0
    max_duration_bins: int = 192
    minimum_duration_bins: int = 2
    minimum_persistent_segment_bins: float = 4.5
    duration_log_sigma: float = 0.65
    duration_candidate_count: int = 11
    duration_prior_fraction: float = 0.35
    em_iterations: int = 10
    em_tolerance: float = 1e-5
    variance_floor: float = 0.05
    weight_floor: float = 1e-6
    minimum_causal_bins: int = 8
    minimum_available_frames: int = 5

    def validate(self) -> None:
        "Reject unsupported structures and numerically unstable ranges."

        if self.n_states != 2:
            raise ValueError("The HSMM requires two anonymous states")
        if not math.isfinite(self.target_bin_seconds) or self.target_bin_seconds <= 0.0:
            raise ValueError("target_bin_seconds must be finite and positive")
        if (
            self.minimum_duration_bins < 1
            or self.max_duration_bins < self.minimum_duration_bins
        ):
            raise ValueError("invalid explicit-duration support")
        if (
            not math.isfinite(self.minimum_persistent_segment_bins)
            or self.minimum_persistent_segment_bins <= self.minimum_duration_bins
        ):
            raise ValueError("invalid persistent-segment abstention floor")
        if not 0.1 <= self.duration_log_sigma <= 2.0:
            raise ValueError("duration_log_sigma is outside the stable range")
        if self.duration_candidate_count < 3:
            raise ValueError("at least three duration candidates are required")
        if not 0.0 < self.duration_prior_fraction <= 2.0:
            raise ValueError("duration_prior_fraction must be in (0, 2]")
        if self.em_iterations < 1:
            raise ValueError("at least one EM iteration is required")
        if not 0.0 < self.em_tolerance < 0.1:
            raise ValueError("em_tolerance is outside the stable range")
        if not 0.0 < self.variance_floor <= 1.0:
            raise ValueError("variance_floor must be in (0, 1]")
        if not 0.0 < self.weight_floor < 0.01:
            raise ValueError("weight_floor must be in (0, 0.01)")
        if self.minimum_causal_bins < 4 or self.minimum_available_frames < 2:
            raise ValueError("minimum sample requirements are too small")


@dataclass(frozen=True)
class HSMMResult:
    "Frame-level context weights and the causal availability mask."

    frame_weights: np.ndarray
    causal_available: np.ndarray


@dataclass(frozen=True)
class _FBResult:
    "Sufficient statistics returned by HSMM forward-backward inference."

    log_evidence: float
    gamma: np.ndarray
    duration_counts: np.ndarray
    initial_counts: np.ndarray
    expected_segments: float


def _logsumexp(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0:
        return -np.inf
    maximum = float(np.max(values))
    if not math.isfinite(maximum):
        return maximum
    return maximum + math.log(float(np.exp(values - maximum).sum()))


def _duration_distribution(
    mode: float,
    sigma: float,
    max_duration: int,
    minimum_duration: int = 1,
) -> np.ndarray:
    "Discretize a log-normal duration distribution over positive bins."

    if (
        mode <= 0.0
        or sigma <= 0.0
        or minimum_duration < 1
        or max_duration < minimum_duration
    ):
        raise ValueError("invalid duration distribution parameters")
    durations = np.arange(1, max_duration + 1, dtype=np.float64)
    location = math.log(float(mode)) + float(sigma) ** 2
    log_probability = (
        -np.log(durations) - 0.5 * ((np.log(durations) - location) / float(sigma)) ** 2
    )
    log_probability[durations < int(minimum_duration)] = -745.0
    log_probability -= _logsumexp(log_probability)
    probabilities = np.maximum(
        np.exp(log_probability),
        np.finfo(np.float64).tiny,
    )
    probabilities /= probabilities.sum()
    return probabilities


def _emission_log_likelihood(
    features: np.ndarray,
    means: np.ndarray,
    variances: np.ndarray,
) -> np.ndarray:
    "Evaluate diagonal-Gaussian emission log likelihoods."

    features = np.asarray(features, dtype=np.float64)
    means = np.asarray(means, dtype=np.float64)
    variances = np.asarray(variances, dtype=np.float64)
    incompatible_shapes = (
        features.ndim != 2
        or means.ndim != 2
        or variances.shape != means.shape
        or means.shape[1] != features.shape[1]
    )
    if incompatible_shapes:
        raise ValueError("emission array shapes are inconsistent")
    invalid_parameters = (
        not np.isfinite(features).all()
        or not np.isfinite(means).all()
        or not np.isfinite(variances).all()
        or bool((variances <= 0.0).any())
    )
    if invalid_parameters:
        raise ValueError("invalid Gaussian emission parameters")
    delta = features[:, None, :] - means[None, :, :]
    terms = (
        np.log(2.0 * np.pi * variances)[None, :, :]
        + delta * delta / variances[None, :, :]
    )
    return -0.5 * np.sum(terms, axis=2)


def _hsmm_forward_backward(
    emission_logp: np.ndarray,
    duration_pmf: np.ndarray,
    initial_probability: np.ndarray,
    terminal_state: int | None = None,
) -> _FBResult:
    "Infer segment and state posteriors for an alternating two-state HSMM."

    emission_logp = np.asarray(emission_logp, dtype=np.float64)
    duration_pmf = np.asarray(duration_pmf, dtype=np.float64)
    initial_probability = np.asarray(initial_probability, dtype=np.float64)
    if emission_logp.ndim != 2:
        raise ValueError("emission_logp must have shape [time, state]")
    n_time, n_states = emission_logp.shape
    if n_states != 2:
        raise ValueError("the implementation is restricted to two states")
    if duration_pmf.ndim == 1:
        duration_pmf = np.tile(duration_pmf[None, :], (n_states, 1))
    if duration_pmf.shape[0] != n_states or duration_pmf.shape[1] < 1:
        raise ValueError("invalid duration PMF shape")
    if initial_probability.shape != (n_states,):
        raise ValueError("invalid initial-state probability shape")
    invalid_probabilities = (
        not np.isfinite(emission_logp).all()
        or not np.isfinite(duration_pmf).all()
        or not np.isfinite(initial_probability).all()
        or bool((duration_pmf <= 0.0).any())
        or bool((initial_probability <= 0.0).any())
    )
    if invalid_probabilities:
        raise ValueError("HSMM probabilities must be finite and strictly positive")

    duration_pmf = duration_pmf / duration_pmf.sum(axis=1, keepdims=True)
    initial_probability = initial_probability / initial_probability.sum()
    if terminal_state is not None and not 0 <= int(terminal_state) < n_states:
        raise ValueError("terminal_state is outside the state range")

    max_duration = duration_pmf.shape[1]
    log_duration = np.log(duration_pmf)
    log_initial = np.log(initial_probability)
    log_transition = np.full(
        (n_states, n_states),
        -np.inf,
        dtype=np.float64,
    )
    log_transition[0, 1] = 0.0
    log_transition[1, 0] = 0.0
    emission_cumsum = np.vstack(
        [
            np.zeros((1, n_states), dtype=np.float64),
            np.cumsum(emission_logp, axis=0),
        ]
    )

    alpha = np.full((n_time, n_states), -np.inf, dtype=np.float64)
    for end in range(n_time):
        durations = np.arange(
            1,
            min(max_duration, end + 1) + 1,
            dtype=np.int64,
        )
        starts = end - durations + 1
        for state in range(n_states):
            segment_emission = (
                emission_cumsum[end + 1, state] - emission_cumsum[starts, state]
            )
            at_start = starts == 0
            previous = np.full(
                len(durations),
                log_initial[state],
                dtype=np.float64,
            )
            noninitial_starts = starts[~at_start]
            previous[~at_start] = alpha[noninitial_starts - 1, 1 - state]
            alpha[end, state] = _logsumexp(
                previous + log_duration[state, durations - 1] + segment_emission
            )

    beta = np.full((n_time, n_states), -np.inf, dtype=np.float64)
    if terminal_state is None:
        beta[-1, :] = 0.0
        log_evidence = _logsumexp(alpha[-1])
    else:
        beta[-1, int(terminal_state)] = 0.0
        log_evidence = float(alpha[-1, int(terminal_state)])
    for end in range(n_time - 2, -1, -1):
        durations = np.arange(
            1,
            min(max_duration, n_time - end - 1) + 1,
            dtype=np.int64,
        )
        future_ends = end + durations
        start = end + 1
        for state in range(n_states):
            terms = []
            for next_state in range(n_states):
                if not math.isfinite(log_transition[state, next_state]):
                    continue
                segment_emission = (
                    emission_cumsum[future_ends + 1, next_state]
                    - emission_cumsum[start, next_state]
                )
                terms.append(
                    log_transition[state, next_state]
                    + log_duration[next_state, durations - 1]
                    + segment_emission
                    + beta[future_ends, next_state]
                )
            beta[end, state] = _logsumexp(np.concatenate(terms))
    if not math.isfinite(log_evidence):
        raise RuntimeError("HSMM evidence is non-finite")

    gamma_difference = np.zeros(
        (n_time + 1, n_states),
        dtype=np.float64,
    )
    duration_counts = np.zeros_like(duration_pmf)
    initial_counts = np.zeros(n_states, dtype=np.float64)
    for end in range(n_time):
        durations = np.arange(
            1,
            min(max_duration, end + 1) + 1,
            dtype=np.int64,
        )
        starts = end - durations + 1
        for state in range(n_states):
            segment_emission = (
                emission_cumsum[end + 1, state] - emission_cumsum[starts, state]
            )
            at_start = starts == 0
            previous = np.full(
                len(durations),
                log_initial[state],
                dtype=np.float64,
            )
            noninitial_starts = starts[~at_start]
            previous[~at_start] = alpha[noninitial_starts - 1, 1 - state]
            log_posterior = (
                previous
                + log_duration[state, durations - 1]
                + segment_emission
                + beta[end, state]
                - log_evidence
            )
            probabilities = np.exp(np.clip(log_posterior, -745.0, 0.0))
            np.add.at(gamma_difference[:, state], starts, probabilities)
            gamma_difference[end + 1, state] -= float(probabilities.sum())
            np.add.at(duration_counts[state], durations - 1, probabilities)
            initial_counts[state] += float(probabilities[at_start].sum())

    gamma = np.cumsum(gamma_difference[:-1], axis=0)
    row_sum = gamma.sum(axis=1, keepdims=True)
    if bool((row_sum <= 0.0).any()) or not np.isfinite(gamma).all():
        raise RuntimeError("invalid HSMM state posterior")
    gamma = np.clip(gamma / row_sum, 0.0, 1.0)
    gamma /= gamma.sum(axis=1, keepdims=True)
    return _FBResult(
        log_evidence=float(log_evidence),
        gamma=gamma,
        duration_counts=duration_counts,
        initial_counts=initial_counts,
        expected_segments=float(duration_counts.sum()),
    )


def _deterministic_two_means(
    features: np.ndarray,
    variance_floor: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Initialize emissions with deterministic two-means clustering."""

    features = np.asarray(features, dtype=np.float64)
    centered = features - features.mean(axis=0, keepdims=True)
    covariance = centered.T @ centered / max(len(features), 1)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    direction = eigenvectors[:, int(np.argmax(eigenvalues))]
    pivot = int(np.argmax(np.abs(direction)))
    if direction[pivot] < 0.0:
        direction = -direction
    projection = centered @ direction
    threshold = float(np.median(projection))
    labels = (projection > threshold).astype(np.int8)
    if len(np.unique(labels)) < 2:
        order = np.argsort(projection, kind="stable")
        labels = np.zeros(len(features), dtype=np.int8)
        labels[order[len(features) // 2 :]] = 1

    means = np.zeros((2, features.shape[1]), dtype=np.float64)
    for _ in range(50):
        old_labels = labels.copy()
        for state in range(2):
            if bool((labels == state).any()):
                means[state] = features[labels == state].mean(axis=0)
            else:
                endpoint = (
                    np.argmin(projection) if state == 0 else np.argmax(projection)
                )
                means[state] = features[int(endpoint)]
        distance = np.sum(
            (features[:, None, :] - means[None, :, :]) ** 2,
            axis=2,
        )
        labels = np.argmin(distance, axis=1).astype(np.int8)
        if np.array_equal(labels, old_labels):
            break

    global_variance = np.var(features, axis=0)
    floor = np.maximum(float(variance_floor) * global_variance, 0.001)
    variances = np.empty_like(means)
    for state in range(2):
        mask = labels == state
        if int(mask.sum()) >= 2:
            variances[state] = np.var(features[mask], axis=0)
        else:
            variances[state] = global_variance
    variances = np.maximum(variances, floor[None, :])
    return means, variances


def _build_causal_features(
    sensor_values: np.ndarray,
    timestamps_s: np.ndarray,
    available: np.ndarray,
    t_query: float,
    config: HSMMConfig,
) -> tuple[np.ndarray, np.ndarray, int, float, int]:
    "Bin a causal history prefix into robust energy features."

    values = np.asarray(sensor_values)
    timestamps = np.asarray(timestamps_s, dtype=np.float64)
    available = np.asarray(available)
    if values.ndim != 3:
        raise ValueError("sensor_values must have shape [frame, channel, sensor]")
    if timestamps.shape != (len(values),) or available.shape != (len(values),):
        raise ValueError("history arrays have inconsistent frame counts")
    if available.dtype != np.bool_:
        raise ValueError("available must be a boolean array")
    if not np.isfinite(t_query):
        raise ValueError("t_query must be finite")
    if not np.isfinite(timestamps).all() or not np.all(np.diff(timestamps) > 0.0):
        raise ValueError("timestamps must be finite and strictly increasing")
    if not np.isfinite(values).all():
        raise ValueError("sensor values must be finite")

    tolerance = max(1e-9, 1e-7 * max(1.0, abs(float(t_query))))
    causal = timestamps <= float(t_query) + tolerance
    causal_indices = np.flatnonzero(causal)
    expected_prefix = (
        np.arange(causal_indices[-1] + 1)
        if len(causal_indices)
        else np.empty(0, dtype=np.int64)
    )
    if len(causal_indices) == 0 or not np.array_equal(
        causal_indices,
        expected_prefix,
    ):
        raise ValueError("the causal observations must form a nonempty prefix")
    n_causal = int(causal_indices[-1] + 1)
    if int(available[:n_causal].sum()) < config.minimum_available_frames:
        raise ValueError("too few available causal frames for HSMM inference")
    if n_causal < 2:
        raise ValueError("at least two causal timestamps are required")

    causal_timestamps = timestamps[:n_causal]
    dt = float(np.median(np.diff(causal_timestamps)))
    deviations = np.abs(np.diff(causal_timestamps) - dt)
    irregular = float(np.max(deviations, initial=0.0)) > max(
        2e-5,
        0.05 * dt,
    )
    if not math.isfinite(dt) or dt <= 0.0 or irregular:
        raise ValueError(
            "HSMM binning requires an approximately regular causal cadence"
        )

    block_frames = max(1, int(round(config.target_bin_seconds / dt)))
    block_frames = min(
        block_frames,
        max(1, n_causal // config.minimum_causal_bins),
    )
    n_bins = int(math.ceil(n_causal / block_frames))
    if n_bins < config.minimum_causal_bins:
        raise ValueError("too few causal bins for HSMM inference")

    frame_bin = np.full(len(values), -1, dtype=np.int32)
    frame_bin[:n_causal] = np.arange(n_causal, dtype=np.int32) // block_frames
    causal_values = np.asarray(values[:n_causal], dtype=np.float64).copy()
    causal_values[~available[:n_causal]] = 0.0
    n_channels = values.shape[1]
    channel_rms = np.zeros((n_bins, n_channels), dtype=np.float64)
    availability_fraction = np.zeros(n_bins, dtype=np.float64)
    for block in range(n_bins):
        begin = block * block_frames
        end = min(n_causal, begin + block_frames)
        block_available = available[begin:end]
        availability_fraction[block] = float(block_available.mean())
        if bool(block_available.any()):
            observed = causal_values[begin:end][block_available]
            channel_rms[block] = np.sqrt(np.mean(observed * observed, axis=(0, 2)))

    positive = np.where(channel_rms > 0.0, channel_rms, np.nan)
    with np.errstate(all="ignore"):
        typical = np.nanmedian(positive, axis=0)
    typical = np.where(
        np.isfinite(typical) & (typical > 0.0),
        typical,
        1.0,
    )
    floor = np.maximum(typical * 1e-5, np.finfo(np.float64).tiny)
    log_energy = np.log(channel_rms + floor[None, :])
    availability_logit = np.log(
        (availability_fraction + 0.5 / block_frames)
        / (1.0 - availability_fraction + 0.5 / block_frames)
    )
    raw_features = np.column_stack([log_energy, availability_logit])
    median = np.median(raw_features, axis=0)
    mad_scale = 1.4826 * np.median(
        np.abs(raw_features - median),
        axis=0,
    )
    std_scale = np.std(raw_features, axis=0)
    scale = np.where(mad_scale > 1e-7, mad_scale, std_scale)
    informative = np.isfinite(scale) & (scale > 1e-8)
    if not bool(informative.any()):
        features = np.zeros((n_bins, 1), dtype=np.float64)
    else:
        features = (raw_features[:, informative] - median[informative]) / scale[
            informative
        ]
        features = np.clip(features, -8.0, 8.0)
    return features, frame_bin, n_causal, dt, block_frames


def _candidate_duration_modes(
    n_bins: int,
    max_duration: int,
    minimum_duration: int,
    count: int,
) -> np.ndarray:
    upper = min(max_duration, n_bins)
    candidates = np.geomspace(
        float(minimum_duration),
        float(upper),
        num=count,
    )
    modes = np.unique(
        np.clip(
            np.rint(candidates).astype(np.int64),
            minimum_duration,
            upper,
        )
    )
    endpoints = np.asarray([minimum_duration, upper], dtype=np.int64)
    return np.unique(np.concatenate([modes, endpoints]))


def _fit_hsmm(
    features: np.ndarray,
    config: HSMMConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, _FBResult]:
    "Fit emissions and one shared explicit-duration distribution."

    n_bins = len(features)
    max_duration = min(config.max_duration_bins, n_bins)
    means, variances = _deterministic_two_means(
        features,
        config.variance_floor,
    )
    initial_probability = np.full(2, 0.5, dtype=np.float64)
    initial_emission = _emission_log_likelihood(
        features,
        means,
        variances,
    )
    modes = _candidate_duration_modes(
        n_bins,
        max_duration,
        config.minimum_duration_bins,
        config.duration_candidate_count,
    )
    candidate_evidence: list[float] = []
    candidate_pmfs: list[np.ndarray] = []
    for mode in modes:
        shared = _duration_distribution(
            float(mode),
            config.duration_log_sigma,
            max_duration,
            config.minimum_duration_bins,
        )
        duration = np.tile(shared[None, :], (2, 1))
        result = _hsmm_forward_backward(
            initial_emission,
            duration,
            initial_probability,
        )
        candidate_pmfs.append(duration)
        candidate_evidence.append(result.log_evidence)

    best_index = int(np.argmax(candidate_evidence))
    duration_pmf = candidate_pmfs[best_index].copy()
    duration_prior = duration_pmf[0].copy()
    previous_evidence: float | None = None
    global_variance = np.var(features, axis=0)
    emission_floor = np.maximum(
        config.variance_floor * global_variance,
        0.001,
    )
    for _ in range(config.em_iterations):
        emission = _emission_log_likelihood(features, means, variances)
        result = _hsmm_forward_backward(
            emission,
            duration_pmf,
            initial_probability,
        )
        occupancy = result.gamma.sum(axis=0)
        for state in range(2):
            if occupancy[state] > 1e-8:
                means[state] = (result.gamma[:, state, None] * features).sum(
                    axis=0
                ) / occupancy[state]
                delta = features - means[state]
                variances[state] = (result.gamma[:, state, None] * delta * delta).sum(
                    axis=0
                ) / occupancy[state]
        variances = np.maximum(variances, emission_floor[None, :])
        variances = np.minimum(variances, 100.0)

        shared_counts = result.duration_counts.sum(axis=0)
        count_total = float(shared_counts.sum())
        prior_mass = config.duration_prior_fraction * max(count_total, 1.0)
        shared_duration = shared_counts + prior_mass * duration_prior
        if config.minimum_duration_bins > 1:
            shared_duration[: config.minimum_duration_bins - 1] = np.finfo(
                np.float64
            ).tiny
        shared_duration = np.maximum(shared_duration, 1e-12)
        shared_duration /= shared_duration.sum()
        duration_pmf = np.tile(shared_duration[None, :], (2, 1))
        initial_probability = np.maximum(
            result.initial_counts + 0.5,
            1e-12,
        )
        initial_probability /= initial_probability.sum()

        if previous_evidence is not None:
            relative_change = abs(result.log_evidence - previous_evidence) / max(
                1.0, abs(previous_evidence)
            )
            if relative_change < config.em_tolerance:
                break
        previous_evidence = result.log_evidence

    emission = _emission_log_likelihood(features, means, variances)
    result = _hsmm_forward_backward(
        emission,
        duration_pmf,
        initial_probability,
    )
    return means, variances, duration_pmf, initial_probability, result


def _query_coassignment(
    emission_logp: np.ndarray,
    duration_pmf: np.ndarray,
    initial_probability: np.ndarray,
    marginal: _FBResult,
) -> np.ndarray:
    "Return each bin's probability of sharing the query bin's state."

    n_bins, n_states = marginal.gamma.shape
    same_state = np.zeros(n_bins, dtype=np.float64)
    query_probability = marginal.gamma[-1]
    for query_state in range(n_states):
        if query_probability[query_state] <= 1e-14:
            continue
        conditional = _hsmm_forward_backward(
            emission_logp,
            duration_pmf,
            initial_probability,
            terminal_state=query_state,
        )
        same_state += query_probability[query_state] * conditional.gamma[:, query_state]
    same_state = np.clip(same_state, 0.0, 1.0)
    same_state[-1] = 1.0
    return same_state


def infer_causal_hsmm_weights(
    sensor_values: np.ndarray,
    timestamps_s: np.ndarray,
    available: np.ndarray,
    t_query: float,
    *,
    config: HSMMConfig | None = None,
) -> HSMMResult:
    """Estimate frame weights from the causal sensor history."""

    settings = HSMMConfig() if config is None else config
    if not isinstance(settings, HSMMConfig):
        raise TypeError("config must be an HSMMConfig")
    settings.validate()
    features, frame_bin, n_causal, _, _ = _build_causal_features(
        sensor_values,
        timestamps_s,
        available,
        t_query,
        settings,
    )
    (
        means,
        variances,
        duration_pmf,
        initial_probability,
        marginal,
    ) = _fit_hsmm(features, settings)
    emission = _emission_log_likelihood(features, means, variances)
    raw_bin_weights = _query_coassignment(
        emission,
        duration_pmf,
        initial_probability,
        marginal,
    )
    mean_segment_bins = float(len(features) / max(marginal.expected_segments, 1e-12))
    segmentation_abstained = (
        mean_segment_bins < settings.minimum_persistent_segment_bins
    )
    bin_weights = (
        np.ones_like(raw_bin_weights) if segmentation_abstained else raw_bin_weights
    )

    available_array = np.asarray(available, dtype=bool)
    causal_available = np.zeros(len(available_array), dtype=bool)
    causal_available[:n_causal] = available_array[:n_causal]
    frame_weights = np.zeros(len(available_array), dtype=np.float64)
    causal_bins = frame_bin[:n_causal]
    frame_weights[:n_causal] = bin_weights[causal_bins]
    frame_weights[causal_available] = np.maximum(
        frame_weights[causal_available],
        settings.weight_floor,
    )
    frame_weights[~causal_available] = 0.0

    selected_weights = frame_weights[causal_available]
    invalid_weights = (
        len(selected_weights) < settings.minimum_available_frames
        or not np.isfinite(selected_weights).all()
        or bool((selected_weights <= 0.0).any())
        or bool((selected_weights > 1.0 + 1e-12).any())
    )
    if invalid_weights:
        raise RuntimeError("invalid causal HSMM frame weights")
    return HSMMResult(
        frame_weights=frame_weights,
        causal_available=causal_available,
    )
