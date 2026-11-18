from dataclasses import asdict

import torch

from baselines import (
    ConditionalNSF,
    DeepEnsembleBaseline,
    EnsembleConfig,
    GaussianBaseline,
    GaussianMixtureResidualBaseline,
    GMRConfig,
    GuidanceBaseline,
    NSFConfig,
    PlainCFM,
    PlainCFMConfig,
)
from morf import MoRF, MoRFConfig

from .data import gaussian_reference, read, save
from .prior import GuidancePriorConfig, train_guidance_prior


_MODELS = {
    "morf": (MoRF, MoRFConfig),
    "ensemble": (DeepEnsembleBaseline, EnsembleConfig),
    "mixture": (GaussianMixtureResidualBaseline, GMRConfig),
    "nsf": (ConditionalNSF, NSFConfig),
    "plain_y": (PlainCFM, PlainCFMConfig),
    "plain_mu": (PlainCFM, PlainCFMConfig),
    "guidance_prior": (GuidanceBaseline, GuidancePriorConfig),
}


class Models:
    def __init__(self, inputs, output, settings):
        self.inputs, self.output, self.settings = inputs, output, settings

    def _config(self, name, seed):
        params = self.settings["models"][name]
        guided = name == "guidance_prior"
        shared = {"seed": seed, "n_samples": self.settings["guidance_draws" if guided else "draws"]}
        if guided or name in ("morf", "plain_y", "plain_mu", "nsf"):
            shared["chunk"] = self.settings["chunk"]
        if guided or name in ("morf", "plain_y", "plain_mu"):
            shared["n_steps"] = self.settings["guidance_steps" if guided else "steps"]
        if guided:
            shared["sampling_seed"] = self.settings["posterior_seed"]
        if name == "mixture":
            shared["mixture_seed"] = seed
        if name in ("plain_y", "plain_mu"):
            shared["condition"] = name.removeprefix("plain_")
        duplicates = shared.keys() & params.keys()
        if duplicates:
            raise ValueError(f"{name}: {sorted(duplicates)} are set by the experiment")
        _, config_type = _MODELS[name]
        return config_type(**params, **shared)

    def _settings_record(self, name, config):
        record = asdict(config)
        if name != "mixture":
            record["evaluation_seed"] = self.settings["observation_seed"]
        return record

    def load(self, method, seed=None, dimension=None, sensors=40, count=8000):
        seed = self.settings["training_seeds"][0] if seed is None else seed
        dimension = self.settings["dimension"] if dimension is None else dimension
        guided = method in ("guidance_qd", "guidance_ld", "guidance_const")
        name = "guidance_prior" if guided else method
        if method == "gaussian":
            problem = self.inputs.problem(dimension, sensors, count)
            return GaussianBaseline(gaussian_reference(problem), n_samples=self.settings["draws"])
        if name not in _MODELS or method == "guidance_prior":
            raise ValueError(f"Unknown posterior sampling method: {method}")
        config = self._config(name, seed)
        problem = self.inputs.problem(dimension, sensors, count)
        folder = self.output / "models" / f"d{dimension}_k{sensors}_n{count}_seed{seed}"
        checkpoint = folder / f"{name}.pt"
        if not checkpoint.exists():
            self.train(name, problem, count, seed, checkpoint)
        if read(checkpoint.with_suffix(".json")) != self._settings_record(name, config):
            raise ValueError(f"Requested settings differ from the fitted model at {checkpoint}")
        if name != "guidance_prior":
            model_type, _ = _MODELS[name]
            return model_type.load(
                checkpoint, reference=gaussian_reference(problem), device=problem.device
            )
        matrix, offset, noise = problem.observation_operator()
        return GuidanceBaseline.load(
            checkpoint,
            observation_matrix=matrix,
            observation_offset=offset,
            noise_std=noise,
            device=problem.device,
        )

    def train(self, method, problem, count, seed, checkpoint):
        config = self._config(method, seed)
        torch.manual_seed(seed)
        reference = gaussian_reference(problem)
        c, y = problem.training_coefficients, problem.training_observations
        if len(c) != count:
            raise ValueError("Training size differs from the source representation")
        vc, vy = problem.validation_coefficients, problem.validation_observations
        if not all(torch.isfinite(v).all() for v in (c, y, vc, vy)):
            raise ValueError("Non-finite training inputs")
        probe = c[:32]
        mean = reference.posterior_mean(y[:32])
        torch.testing.assert_close(
            mean + reference.color(reference.whiten(probe, mean)), probe
        )
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        print(
            f"Training {method}: seed={seed}, modes={problem.modal_dimension}, sensors={problem.sensor_count}, N={count}",
            flush=True,
        )
        temporary = checkpoint.with_suffix(".partial.pt")
        if method == "guidance_prior":
            network, metadata = train_guidance_prior(
                c, vc, config, evaluation_seed=self.settings["observation_seed"]
            )
            torch.save({"state_dict": network.state_dict(), **metadata}, temporary)
        else:
            model_type, _ = _MODELS[method]
            model = model_type(reference, config, device=problem.device)
            if method == "mixture":
                model.fit(y, c)
                if not model.selected_candidate_audit["converged"]:
                    raise RuntimeError("Mixture fit did not converge")
            else:
                model.fit(y, c, vy, vc, evaluation_seed=self.settings["observation_seed"])
            model.save(temporary)
        save(checkpoint.with_suffix(".json"), self._settings_record(method, config))
        temporary.replace(checkpoint)
