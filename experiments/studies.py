import numpy as np
import torch

from .data import arrays
from .history import (
    fit_weighted_final,
    query_endpoint,
    rolling_weights,
    selection_for_arm,
)
from .hsmm import HSMMConfig, infer_causal_hsmm_weights
from .statistics import (
    _clean,
    _fit,
    _master_noise,
    _reference_from_problem,
    ace,
    activation,
    complete_run_bootstrap,
    moment_diagnostics,
    observable_moments,
    prepare,
    prepare_ace,
    scalar_clean_control,
    wilson,
)


def gate(runner):
    def compute():
        problem = runner.inputs.problem(runner.settings["dimension"], count=runner.training_count)
        ref = _reference_from_problem(problem)
        plain = prepare(ref["signal"], ref["noise"])
        corrected = prepare(ref["signal"] + ref["truncation"], ref["noise"])
        tau = runner.inputs.calibration[f"d{problem.modal_dimension}_k{problem.sensor_count}"]
        rows, moments = [], []
        for index in range(100):
            record = arrays(
                runner.inputs.root / "histories/gate" / f"check_{index:03d}.npz"
            )
            clean = _clean(record, ref["scales"], 40)
            noise = _master_noise(2026102040 + index, len(clean), 40)
            # Diagnostics always need an unshifted control, even off the plotted grid.
            for scale in dict.fromkeys([*runner.settings["gate_scales"], 1]):
                y = scalar_clean_control(clean, ref["mean"], noise, scale)
                av, ag = (
                    _fit(y, ref["mean"], prepared) for prepared in (plain, corrected)
                )
                rows.append(
                    {
                        "scale": scale,
                        "ordinary": bool(activation(av, tau)),
                        "corrected": bool(activation(ag, tau)),
                    }
                )
                if scale == 1:
                    moments.append(
                        moment_diagnostics(
                            y, ref["mean"], ref["signal"], ref["noise"], av
                        )
                    )
            print(f"Gate histories: {index + 1}/100", flush=True)
        curves = {}
        for method in ("ordinary", "corrected"):
            curves[method] = []
            for scale in runner.settings["gate_scales"]:
                active = sum(row[method] for row in rows if row["scale"] == scale)
                curves[method].append(
                    {
                        "scale": scale,
                        "active": active,
                        "histories": 100,
                        "rate": active / 100,
                        "wilson95": list(wilson(active, 100)),
                    }
                )
        return {
            "scales": runner.settings["gate_scales"],
            "gate_curves": curves,
            "quantiles": {
                key: np.quantile(
                    [m[key] for m in moments], [0.025, 0.5, 0.975]
                ).tolist()
                for key in ("f_mu", "r2_v", "rshape_v")
            },
        }

    result = runner.cached("gate/results", compute)
    runner.put("fig09", {key: result[key] for key in ("scales", "gate_curves")})
    return result


def diagnostics(runner):
    reference_ranges = gate(runner)["quantiles"]
    problem = runner.inputs.problem(runner.settings["dimension"], count=runner.training_count)
    ref = _reference_from_problem(problem)
    rows, fits, scores = {}, {}, {}
    for index, domain in enumerate(runner.settings["domains"]):
        result = runner.cached(
            f"main/{domain}/morf_seed{runner.primary_seed}", lambda: runner.pair(domain)
        )
        fits[domain], scores[domain] = result["fit"], result["scores"]
        record = arrays(runner.inputs.root / "targets" / domain / "diag_obs.npz")
        y = _clean(record, ref["scales"], 40)
        y += _master_noise(2026101340 + index, len(y), 40)
        metrics = observable_moments(
            y, ref["mean"], ref["signal"], ref["noise"], fits[domain]["variance_scale"]
        )
        rows[domain] = [
            metrics[key]
            for key in (
                "mean_shift_second_moment_trace_fraction",
                "source_centered_second_moment_relative_residual",
                "centered_shape_relative_residual",
            )
        ]
    domains = [
        "U0",
        "O_HF",
        "O_HD",
        "O_DSH",
        "O_LH",
        "O_LD",
        "O_DS",
        "O_BA",
        "O_LM",
        "C_REF",
        "C_MEAN",
        "C_COM",
        "C_LAT",
        "C_MIX",
    ]
    domains = [d for d in domains if d in rows] + [d for d in rows if d not in domains]
    performance = {}
    for metric, factor in (("ACE_M", 100), ("nCRPS_M", 1)):
        base = np.array([scores[d]["base"][metric] * factor for d in domains])
        ast = np.array([scores[d]["bures"][metric] * factor for d in domains])
        performance[metric] = {
            "base_percent": base.tolist(),
            "ast_percent": ast.tolist(),
            "delta_percentage_points": (ast - base).tolist(),
        }
    runner.put(
        "figS2",
        {
            "figure_domains": domains,
            "values_percent": (100 * np.asarray([rows[d] for d in domains]).T).tolist(),
            "gate_active": {d: fits[d]["apply_transport"] for d in domains},
            "transport_scale_alpha_v": {d: fits[d]["variance_scale"] for d in domains},
            "source_history_quantiles_unscaled": reference_ranges,
            "performance": performance,
        },
    )


def context(runner):
    if not runner.operational:
        raise ValueError("The context study averages results over operational (O_) domains")
    all_rows, base_values = {}, []
    for di, domain in enumerate(runner.operational):

        def compute():
            problem, truth, _, _, history, base = runner.predict(domain)
            adapter = runner.inputs.adapter(problem)
            prepared = prepare_ace(problem, truth)
            pool = arrays(runner.inputs.root / "targets" / domain / "ctx_obs.npz")
            rows, cache = [], {}
            base_value = ace(base, prepared, chunk=1)
            for n in runner.settings["context_grid"]:
                for repeat in range(runner.settings["context_repetitions"]):
                    rng = np.random.default_rng(
                        2026101300 + di * 100000 + n * 200 + repeat
                    )
                    indices, sample = complete_run_bootstrap(pool["seed_run"], n, rng)
                    fit = adapter.fit(
                        history[torch.as_tensor(indices, device=history.device)]
                    )
                    key = (
                        (fit.variance_scale, fit.apply_transport)
                        if fit.apply_transport
                        else (1.0, False)
                    )
                    if key not in cache:
                        cache[key] = ace(adapter.apply(base, fit), prepared, chunk=1)
                    rows.append(
                        {
                            "n": n,
                            "repeat": repeat,
                            "ACE_M": cache[key],
                            "alpha_v": fit.variance_scale,
                            "drawn_blocks": sample["drawn_blocks"],
                        }
                    )
                print(f"Context {domain}: {n}", flush=True)
            return {"rows": rows, "base": base_value}

        result = runner.cached(f"context/{domain}", compute)
        all_rows[domain] = result["rows"]
        base_values.append(result["base"])
    grid = runner.settings["context_grid"]
    mean, limits = [], []
    for n in grid:
        values = [
            np.mean(
                [
                    row["ACE_M"]
                    for rows in all_rows.values()
                    for row in rows
                    if row["n"] == n and row["repeat"] == repeat
                ]
            )
            for repeat in range(runner.settings["context_repetitions"])
        ]
        mean.append(100 * float(np.mean(values)))
        limits.append((100 * np.quantile(values, [0.025, 0.975])).tolist())
    sd = {
        d: [
            float(np.std([row["alpha_v"] for row in rows if row["n"] == n], ddof=1))
            if runner.settings["context_repetitions"] > 1 else None
            for n in grid
        ]
        for d, rows in all_rows.items()
    }
    blocks = []
    for n in grid:
        counts = [r["drawn_blocks"] for rows in all_rows.values() for r in rows if r["n"] == n]
        lo, hi = min(counts), max(counts)
        blocks.append(lo if lo == hi else f"{lo}–{hi}")
    runner.put(
        "fig11",
        {
            "context_grid": grid,
            "ace_mean_percent": mean,
            "ace_q025_q975_percent": np.asarray(limits).T.tolist(),
            "base_ace_percent": 100 * float(np.mean(base_values)),
            "alpha_v_sd": sd,
            "drawn_blocks": blocks,
            "context_repetitions": runner.settings["context_repetitions"],
        },
    )


def recurrent(runner):
    """Evaluate histories with dwell lengths specified in four-second frames."""
    records = []
    settings = HSMMConfig(**runner.settings["hsmm"])
    settings.validate()
    for state, domain in enumerate(("O_LD", "O_DSH")):
        if domain not in runner.settings["domains"]:
            continue

        def compute():
            problem, truth, _, _, context_values, base = runner.predict(domain)
            adapter = runner.inputs.adapter(problem)
            prepared = prepare_ace(problem, truth)
            rows, cache = [], {}
            for arm, values in (
                ("base", base),
                ("full_context", adapter.apply(base, adapter.fit(context_values))),
            ):
                rows.append(
                    {
                        "state": domain,
                        "arm": arm,
                        "M_occurrences": 0,
                        "context_size": len(context_values),
                        "ACE_M": ace(values, prepared, chunk=1),
                    }
                )
            for di, dwell in enumerate(runner.settings["history_dwells"]):
                for seed in runner.settings["history_seeds"]:
                    data = arrays(
                        runner.inputs.root
                        / "histories/recurrent"
                        / f"L{dwell}_h{seed}.npz"
                    )
                    physical = torch.as_tensor(
                        data["sensor_values"],
                        device=problem.device,
                        dtype=torch.float32,
                    )
                    scales = torch.as_tensor(
                        problem.sensor_scales[:4], device=problem.device
                    ).reshape(1, 4, 1)
                    clean = (physical / scales).reshape(len(physical), 160)
                    generator = torch.Generator(device=problem.device).manual_seed(
                        67000 + 100 * seed + di
                    )
                    observations = clean + 0.05 * torch.randn(
                        clean.shape,
                        generator=generator,
                        device=problem.device,
                        dtype=torch.float32,
                    )
                    occurrences = len(np.unique(data["episode_id"][data["state_code"] == state]))
                    dwell_seconds = dwell * float(np.median(np.diff(data["timestamps_s"])))
                    time, _ = query_endpoint(
                        data["timestamps_s"],
                        data["available"],
                        data["state_code"],
                        data["episode_id"],
                        data["stable"],
                        state,
                    )
                    causal = selection_for_arm(
                        "pooled",
                        timestamps_s=data["timestamps_s"],
                        available=data["available"],
                        t_query=time,
                    )
                    inferred = infer_causal_hsmm_weights(
                        observations.reshape(-1, 4, 40).cpu().numpy(),
                        data["timestamps_s"],
                        data["available"],
                        time,
                        config=settings,
                    )
                    if not np.array_equal(inferred.causal_available, causal):
                        raise ValueError("HSMM causal mask mismatch")
                    for arm in ("pooled", "rolling", "state_labelled", "hsmm"):
                        mask = (
                            causal
                            if arm != "state_labelled"
                            else selection_for_arm(
                                "state_labelled",
                                timestamps_s=data["timestamps_s"],
                                available=data["available"],
                                t_query=time,
                                state_code=data["state_code"],
                                stable=data["stable"],
                                target_code=state,
                            )
                        )
                        current = observations[
                            torch.as_tensor(mask, device=problem.device)
                        ]
                        if arm in ("rolling", "hsmm"):
                            weights = (
                                rolling_weights(
                                    data["timestamps_s"], mask, time, dwell_seconds
                                )
                                if arm == "rolling"
                                else inferred.frame_weights[mask]
                            )
                            fit, _ = fit_weighted_final(
                                adapter,
                                current,
                                torch.as_tensor(weights, device=problem.device),
                            )
                        else:
                            fit = adapter.fit(current)
                        key = (
                            (fit.variance_scale, fit.apply_transport)
                            if fit.apply_transport
                            else (1.0, False)
                        )
                        if key not in cache:
                            cache[key] = ace(
                                adapter.apply(base, fit), prepared, chunk=1
                            )
                        rows.append(
                            {
                                "state": domain,
                                "arm": arm,
                                "M_occurrences": occurrences,
                                "dwell_minutes": dwell_seconds / 60,
                                "day_seed": seed,
                                "ACE_M": cache[key],
                            }
                        )
                    print(f"Recurrent {domain}: dwell={dwell}, seed={seed}", flush=True)
            return rows

        records.extend(runner.cached(f"recurrent/{domain}", compute))
    if not records:
        raise ValueError("The recurrent histories encode the two states O_LD and O_DSH")
    runner.put("figS3", records)
