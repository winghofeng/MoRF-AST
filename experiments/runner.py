import gc
from dataclasses import asdict

import numpy as np
import torch

from bridge_sim import GridSpec, default_bridge, grid_coords
from metrics.field import MOMENT_CHANNELS, RELIABILITY_LEVELS

from .data import Inputs, gaussian_reference, read, save
from .models import Models
from .sampling import sample_model
from .scoring import FieldScorer, summaries
from .sensors import SensorError
from .statistics import projection_error
from .transports import ablation_samples


class Runner:
    def __init__(self, data, output, settings, device):
        self.inputs = Inputs(data, settings, device)
        self.output, self.settings = output, settings
        self.models = Models(self.inputs, output, settings)
        self.curves_path = output / "figure_data/curves.json"
        self.curves = read(self.curves_path) if self.curves_path.exists() else {}
        self.operational = [d for d in settings["domains"] if d.startswith("O_")]
        self.display_domains = [d for d in settings["domains"] if d == "U0" or d.startswith("O_")]
        if not self.display_domains:
            self.display_domains = list(settings["domains"])
        self.primary_seed = settings["training_seeds"][0]
        self.training_count = len(self.inputs.payload["training_coefficients"])

    def put(self, name, data):
        self.curves[name] = data
        save(self.curves_path, self.curves)
        print(f"{name}: saved", flush=True)

    def cached(self, key, compute):
        file = self.output / "results" / f"{key}.json"
        if file.exists():
            return read(file)
        value = compute()
        save(file, value)
        return value

    def predict(
        self,
        domain,
        method="morf",
        seed=None,
        dimension=None,
        sensors=40,
        count=None,
        steps=None,
        draws=None,
        error=None,
    ):
        cfg = self.settings
        count = self.training_count if count is None else count
        seed = self.primary_seed if seed is None else seed
        dimension = cfg["dimension"] if dimension is None else dimension
        steps = cfg["steps"] if steps is None else steps
        draws = cfg["draws"] if draws is None else draws
        model = self.models.load(method, seed, dimension, sensors, count)
        problem, truth, ids, query, context = self.inputs.observations(
            domain, dimension, sensors, error, count=count
        )
        key = "source_validation_selection" if domain == "S_val" else domain
        with torch.no_grad():
            probe = sample_model(
                model,
                method,
                query[:2],
                n_samples=min(64, draws),
                steps=steps,
                seed=cfg["posterior_seed"] + 9000000,
                chunk=2,
                sample_key=key,
            )
            if not torch.isfinite(probe).all():
                raise FloatingPointError("Sampling sanity failed")
            base = sample_model(
                model,
                method,
                query,
                n_samples=draws,
                steps=steps,
                seed=cfg["posterior_seed"],
                chunk=cfg["chunk"],
                sample_key=key,
            )
        del model, probe
        return problem, truth, ids, query, context, base

    def score(self, problem, truth, posterior, normalization=None):
        with torch.no_grad():
            result, _, stats = FieldScorer(problem, self.inputs.definition).score(
                truth, posterior, chunk_size=1, pixel_chunk_size=2048
            )
        if normalization is not None:
            stats["truth_energy"] = np.concatenate(
                [
                    np.square(normalization[i : i + 16].astype(np.float64)).mean((2, 3))
                    for i in range(0, len(normalization), 16)
                ]
            )
            result, _ = summaries(stats)
        result["SCE_M"] = float(
            (stats["coverage"].mean(0) - np.asarray(RELIABILITY_LEVELS)[:, None])[
                :, list(MOMENT_CHANNELS)
            ].mean()
        )
        return result

    def pair(self, domain, method="morf", **kwargs):
        problem, truth, _, _, context, base = self.predict(domain, method, **kwargs)
        adapter = self.inputs.adapter(problem)
        fit = adapter.identity_fit() if domain == "S_val" else adapter.fit(context)
        scores = {
            arm: self.score(problem, truth, values)
            for arm, values in (("base", base), ("bures", adapter.apply(base, fit)))
        }
        return {"scores": scores, "fit": asdict(fit)}

    def main_results(self):
        records, routing = [], {}
        for seed in self.settings["training_seeds"]:
            domains = self.settings["domains"] if seed == self.primary_seed else self.display_domains
            for domain in domains:
                for method in self.settings["main_methods"]:
                    if method == "gaussian" and seed != self.primary_seed:
                        continue
                    key = f"main/{domain}/{method}_seed{seed}"
                    result = self.cached(
                        key, lambda: self.pair(domain, method, seed=seed)
                    )
                    for arm, score in result["scores"].items():
                        records.append(
                            {
                                "domain": domain,
                                "method": method,
                                "seed": seed,
                                "arm": arm,
                                **score,
                            }
                        )
                    # The gate fit depends on the observations and Gaussian reference.
                    if seed == self.primary_seed and domain not in routing:
                        routing[domain] = result["fit"]
                    print(key, flush=True)
        return records, routing

    def domain_comparison(self):
        records, fits = self.main_results()
        points, signed = [], []
        for domain in self.display_domains:
            for method in self.settings["main_methods"]:
                for arm in ("base", "bures"):
                    rows = [
                        r
                        for r in records
                        if (r["domain"], r["method"], r["arm"]) == (domain, method, arm)
                    ]
                    row = {"domain": domain, "method": method, "arm": arm}
                    for metric in ("nCRPS_M", "ACE_M"):
                        values = [r[metric] for r in rows]
                        row[metric + "_mean"] = float(np.mean(values))
                        row[metric + "_sd"] = (
                            float(np.std(values, ddof=1)) if len(values) > 1 else None
                        )
                    points.append(row)
                    values = [100 * r["SCE_M"] for r in rows]
                    signed.append(
                        {
                            "domain": domain,
                            "method": method,
                            "arm": arm,
                            "SCE_pp": float(np.mean(values)),
                            "n_seeds": len(values),
                            "SD_pp": float(np.std(values, ddof=1))
                            if len(values) > 1
                            else None,
                        }
                    )
        routing = {
            d: {
                "variance_scale": f["variance_scale"],
                "action": (
                    "I"
                    if not f["apply_transport"]
                    else "E"
                    if f["variance_scale"] > 1
                    else "C"
                ),
            }
            for d, f in fits.items()
        }
        self.put("fig03", points)
        self.put("fig04", {"points": signed, "routing": routing})

    def spatial(self):
        event = self.settings["fixed_field_event"]
        output = {}
        for method, name in (
            ("morf", "base"),
            ("ensemble", "ensemble"),
            ("mixture", "mcmc"),
        ):
            problem, truth, _, _, context, base = self.predict("O_HD", method)
            arms = [(name, base[event])]
            if method == "morf":
                adapter = self.inputs.adapter(problem)
                arms.append(
                    ("cfm_da", adapter.apply(base, adapter.fit(context))[event])
                )
            for label, coefficients in arms:
                fields = torch.cat(
                    [
                        problem.decode(coefficients[i : i + 64])[:, 6]
                        for i in range(0, len(coefficients), 64)
                    ]
                )
                output[label + "_mean"] = fields.mean(0).cpu().numpy()
                output[label + "_std"] = fields.std(0).cpu().numpy()
            x, y = grid_coords(default_bridge(), GridSpec(nx=128, ny=128), device="cpu")
            output.update(
                gt=truth[event, 6].astype(np.float64),
                x=x.numpy(),
                y=y.numpy(),
                sensors_rc=problem.sensor_indices.cpu().numpy(),
            )
        destination = self.output / "figure_data/field_showcase.npz"
        destination.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(destination, **output)

    def training_amount(self):
        points = []
        for count in self.settings["training_sizes"]:
            for method in ("morf", "plain_y", "plain_mu", "gaussian"):
                values = []
                seeds = [self.primary_seed] if method == "gaussian" else self.settings["training_seeds"]
                for seed in seeds:

                    def compute():
                        problem, truth, _, _, _, base = self.predict(
                            "U0", method, seed=seed, count=count
                        )
                        return self.score(problem, truth, base)

                    result = self.cached(
                        f"training/N{count}_{method}_seed{seed}", compute
                    )
                    values.append(result["Mstar"])
                points.append(
                    {
                        "N": count,
                        "method": method,
                        "NRMSE_percent": float(np.mean(values)),
                        "NRMSE_SD_percent": float(np.std(values, ddof=1))
                        if len(values) > 1
                        else None,
                    }
                )
        self.put("fig06", points)

    def guidance(self):
        points = []
        for domain in self.display_domains:
            for method in ("morf", "gaussian", "guidance_qd", "guidance_ld"):
                result = self.cached(
                    f"guidance/{domain}_{method}",
                    lambda: self.pair(
                        domain,
                        method,
                        steps=self.settings["guidance_steps"],
                        draws=self.settings["guidance_draws"],
                    ),
                )
                for arm in ("base", "bures") if method == "morf" else ("base",):
                    points.append(
                        {
                            "domain": domain,
                            "method": method,
                            "arm": arm,
                            **result["scores"][arm],
                        }
                    )
        self.put("fig07", points)

    def ablation(self):
        points = []
        for domain in self.display_domains:

            def compute():
                problem, truth, _, query, context, base = self.predict(domain)
                adapter = self.inputs.adapter(problem)
                fit = adapter.fit(context)
                model = self.models.load(
                    "morf", self.primary_seed, self.settings["dimension"], count=self.training_count
                )
                subset = torch.randperm(
                    len(context), generator=torch.Generator().manual_seed(12345)
                )[:600].to(context.device)
                with torch.no_grad():
                    context_samples = sample_model(
                        model,
                        "morf",
                        context[subset],
                        n_samples=self.settings["draws"],
                        steps=self.settings["steps"],
                        seed=self.settings["posterior_seed"],
                        chunk=self.settings["chunk"],
                        sample_key=domain,
                    )
                return [
                    {"domain": domain, "arm": arm, **self.score(problem, truth, values)}
                    for arm, values in ablation_samples(
                        base,
                        query,
                        gaussian_reference(problem),
                        adapter,
                        fit,
                        context_samples,
                    )
                ]

            points.extend(self.cached(f"ablation/{domain}", compute))
        self.put("fig08", points)

    def dimension(self):
        if not self.operational:
            raise ValueError("The dimension study averages results over operational (O_) domains")
        points, projections = [], {}
        for dimension in self.settings["dimensions"]:
            records, errors = [], []
            for domain in self.operational:

                def compute():
                    problem, truth, _, _, context, base = self.predict(
                        domain, dimension=dimension
                    )
                    adapter = self.inputs.adapter(problem)
                    ast = adapter.apply(base, adapter.fit(context))
                    projected = np.empty_like(truth)
                    for i in range(0, len(truth), 16):
                        projected[i : i + 16] = (
                            problem.decode(problem.encode(truth[i : i + 16]))
                            .cpu()
                            .numpy()
                        )
                    scores = [
                        {
                            "d": dimension,
                            "truth": label,
                            "arm": arm,
                            **self.score(problem, target, values, normalization=truth),
                        }
                        for label, target in (("raw", truth), ("projected", projected))
                        for arm, values in (("base", base), ("ast", ast))
                    ]
                    return {
                        "scores": scores,
                        "projection": projection_error(
                            truth, projected, problem.scoring_mask
                        )["projection_NRMSE_M"],
                    }

                result = self.cached(f"dimension/d{dimension}_{domain}", compute)
                records.extend(result["scores"])
                errors.append(result["projection"])
            projections[str(dimension)] = float(np.mean(errors))
            for truth in ("raw", "projected"):
                for arm in ("base", "ast"):
                    group = [
                        r for r in records if r["truth"] == truth and r["arm"] == arm
                    ]
                    points.append(
                        {
                            "d": dimension,
                            "truth": truth,
                            "arm": arm,
                            **{
                                m: float(np.mean([r[m] for r in group]))
                                for m in ("Mstar", "nCRPS_M", "ACE_M")
                            },
                        }
                    )
        self.put("fig10", {"points": points, "projection": projections,
                           "main_dimension": self.settings["dimension"]})

    def sensor_count(self):
        domains = [d for d in ("O_HF", "O_LH") if d in self.settings["domains"]] or self.display_domains
        points = []
        for count in self.settings["sensor_counts"]:
            pairs = [
                self.cached(
                    f"sensors/k{count}_{domain}",
                    lambda domain=domain: self.pair(domain, sensors=count),
                )
                for domain in domains
            ]
            for arm, label in (("base", "morf_noda"), ("bures", "morf")):
                points.append(
                    {
                        "k": count,
                        "domains": domains,
                        "arm": label,
                        **{
                            m: float(np.mean([p["scores"][arm][m] for p in pairs]))
                            for m in ("nCRPS_M", "ACE_M")
                        },
                    }
                )
        self.put("fig12", points)

    def budget(self):
        points = []
        for steps in self.settings["steps_grid"]:

            def compute():
                problem, truth, _, _, _, base = self.predict(
                    "S_val", steps=steps, draws=max(self.settings["draws_grid"])
                )
                return [
                    {
                        "steps": steps,
                        "samples": draws,
                        "scores": self.score(problem, truth, base[:, :draws]),
                    }
                    for draws in self.settings["draws_grid"]
                ]

            points.extend(self.cached(f"budget/s{steps}", compute))
        self.put("figS1", {"points": points, "steps": self.settings["steps"],
                           "draws": self.settings["draws"]})

    def mismatch(self):
        errors = [SensorError()]
        for kind, value in (
            ("iid", 0.5),
            ("iid", 1.5),
            ("correlated", 0.5),
            ("heteroscedastic", 4),
            ("bias", 2),
            ("gain", 0.9),
            ("gain", 1.1),
        ):
            errors.extend(SensorError(kind, value, flag) for flag in (False, True))
        points = []
        domains = [d for d in ("U0", "O_HF", "O_LH") if d in self.settings["domains"]] or self.display_domains
        for domain in domains:
            for error in errors:
                result = self.cached(
                    f"mismatch/{domain}_{error.key}",
                    lambda: self.pair(domain, error=error),
                )
                for arm, score in result["scores"].items():
                    points.append(
                        {
                            "domain": domain,
                            "arm": arm,
                            "tag": error.key,
                            "nCRPS_percent": score["nCRPS_M"],
                            "ACE_percent": 100 * score["ACE_M"],
                        }
                    )
        self.put("figS4", points)

    def clear(self):
        self.inputs._problem = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
