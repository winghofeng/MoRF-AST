import json
from pathlib import Path

import numpy as np
import torch

from bridge_data import ModalBridgeProblem, ObservationContext
from bridge_data.domains import TARGET_DOMAINS, context_seed
from morf import GaussianReference, ScaleTransportAdapter

from .sensors import SensorError, observe


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return dict(data)


def gaussian_reference(problem):
    matrix, offset, noise = problem.observation_operator()
    return GaussianReference.standard_normal(matrix, noise, observation_offset=offset)


class _CalibrationBands(dict):
    """Frozen AST bands keyed by POD dimension and FPS prefix."""

    def __init__(self, root, settings, source):
        super().__init__(read(root / "calibration.json"))
        self.root, self.settings, self.source = root, settings, source

    def __missing__(self, key):
        available = ", ".join(sorted(self))
        pool = self.settings.get("source_calibration_pool")
        if not pool:
            raise ValueError(
                f"No AST calibration for {key}. Available calibrations: {available}. "
                "Set source_calibration_pool to an independent source-null observation NPZ "
                "to calibrate a new FPS prefix."
            )
        dimension, sensors = map(int, key.removeprefix("d").split("_k"))
        # Gate calibration uses the full source fit and the CPU likelihood grid.
        problem = ModalBridgeProblem(self.root, dimension=dimension, source=self.source)
        if sensors != 40:
            problem = problem.with_sensor_count(sensors)
        band = self._calibrate(problem, self.root / pool)
        self[key] = band
        return band

    def _calibrate(self, problem, pool_path):
        """Freeze the whole-run bootstrap threshold, then check 100 independent histories."""
        from .statistics import (
            _fit,
            _master_noise,
            _reference_from_problem,
            activation,
            fit_squares,
            prepare,
        )

        reference = _reference_from_problem(problem)
        corrected = prepare(
            reference["signal"] + reference["truncation"], reference["noise"]
        )
        k = problem.sensor_count
        pool = ObservationContext.load(pool_path)
        runs, groups, counts = np.unique(
            pool.event_ids, return_inverse=True, return_counts=True
        )
        if len(runs) != 250 or not np.all(counts == 6):
            raise ValueError(
                "Calibration requires 250 independent six-frame source runs"
            )
        used_runs = set(np.asarray(self.source["training_ids"]).tolist())
        used_runs.update(np.asarray(self.source["validation_ids"]).tolist())
        if not used_runs.isdisjoint(runs):
            raise ValueError("Calibration runs overlap the fitted source reference")
        for domain in TARGET_DOMAINS:
            for path in (self.root / "targets" / domain).glob("*.npz"):
                with np.load(path, allow_pickle=False) as target:
                    if np.intersect1d(runs, target["seed_run"]).size:
                        raise ValueError(
                            f"Calibration runs overlap the target split {path}"
                        )
        used_runs.update(runs)

        def noisy(record, seed):
            clean = record.standardized(problem.sensor_scales)
            return clean.reshape(-1, 4, 40)[:, :, :k].reshape(
                -1, 4 * k
            ).numpy() + _master_noise(seed, len(clean), k)

        centered = noisy(pool, 2026101040) - reference["mean"]
        squared = (centered @ corrected["projection"].T) ** 2
        totals = np.zeros((len(runs), squared.shape[1]))
        np.add.at(totals, groups, squared)
        weights = np.random.default_rng(2026101140).multinomial(
            250, np.full(250, 1 / 250), size=1000
        )
        alpha = fit_squares((weights @ totals) / (weights @ counts)[:, None], corrected)
        tau = float(
            np.exp(np.quantile(np.abs(np.log(alpha)), 0.95, method="higher") + 1e-12)
        )

        activations = 0
        for index in range(100):
            record = ObservationContext.load(
                self.root / "histories/gate" / f"check_{index:03d}.npz"
            )
            ids, frames = np.unique(record.event_ids, return_counts=True)
            if (
                len(ids) != 250
                or not np.all(frames == 6)
                or not used_runs.isdisjoint(ids)
            ):
                raise ValueError(
                    f"Invalid independent source runs in check_{index:03d}"
                )
            used_runs.update(ids)
            estimate = _fit(
                noisy(record, 2026102040 + index), reference["mean"], corrected
            )
            activations += int(activation(estimate, tau))
        if activations > 5:
            raise ValueError(
                f"Source gate d{problem.modal_dimension}_k{k} activated on {activations}/100 "
                "independent null histories, exceeding the five-history limit"
            )
        return tau


class Inputs:
    def __init__(self, root, settings, device):
        self.root, self.settings, self.device = Path(root), settings, device
        self.payload = torch.load(
            self.root / "source.pt", map_location="cpu", weights_only=True
        )
        self.definition = read(self.root / "scoring.json")
        self.calibration = _CalibrationBands(self.root, settings, self.payload)
        self._problem = None
        self._problem_key = None

    def problem(self, dimension=192, sensors=40, count=8000):
        if self._problem is None or self._problem_key != (dimension, count):
            self._problem = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            self._problem = ModalBridgeProblem(
                self.root,
                dimension=dimension,
                count=count,
                device=self.device,
                evaluation_seed=self.settings["observation_seed"],
                source=self.payload,
            )
            self._problem_key = (dimension, count)
        return (
            self._problem if sensors == 40 else self._problem.with_sensor_count(sensors)
        )

    def observations(self, domain, dimension=192, sensors=40, error=None, count=8000):
        problem = self.problem(dimension, sensors, count)
        dataset = problem.field_dataset(domain)
        error = error or SensorError()
        noise = problem.task.observation_noise_std
        seed = problem.task.evaluation_seed
        if domain == "S_val" and error.kind == "nominal":
            # Source validation uses the Gaussian reference's float64 measurement stream.
            clean = self.payload["validation_observations"].to(problem.device)
            generator = torch.Generator(device=problem.device).manual_seed(seed)
            master = self.problem(dimension, count=count)
            query = gaussian_reference(master).add_observation_noise(
                clean, generator=generator
            )
            query = problem.select_observations(query)
        elif error.kind == "nominal":
            query = problem.generate_observations(dataset.fields)
        else:
            clean = problem.master_clean_observations(dataset.fields)
            query = problem.select_observations(
                observe(clean, nominal_std=noise, seed=seed, error=error)
            )
        if domain == "S_val":
            # The source-validation arm uses identity transport and has no context in the inputs.
            history = query.new_empty((0, problem.observation_count))
        else:
            record = problem.context_record(domain)
            if np.intersect1d(dataset.event_ids, record.event_ids).size:
                raise ValueError(f"{domain}: context and test share physical runs")
            clean = record.standardized(problem.sensor_scales, device=problem.device)
            history = problem.select_observations(
                observe(
                    clean,
                    nominal_std=noise,
                    seed=context_seed(domain),
                    error=error,
                    is_context=True,
                )
            )
        return problem, dataset.fields, dataset.event_ids, query, history

    def adapter(self, problem):
        key = f"d{problem.modal_dimension}_k{problem.sensor_count}"
        band = self.calibration[key]
        return ScaleTransportAdapter(
            gaussian_reference(problem),
            truncation_covariance=problem.truncation_covariance(),
            equivalence_band=band,
        )
