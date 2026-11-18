from __future__ import annotations


import torch


def sample_model(
    model,
    method,
    observations,
    *,
    n_samples,
    steps,
    seed=1729,
    chunk=8,
    sample_key=None,
) -> torch.Tensor:
    "Draw exactly M posterior coefficients using each native model's API."
    arguments = {"n_samples": int(n_samples), "seed": int(seed)}
    if method in ("morf", "mixture") and sample_key is not None:
        arguments["sample_key"] = "C_REF" if sample_key == "C_MEAN" else sample_key
    guided = method.startswith("guidance_")
    if guided or method in ("morf", "plain_y", "plain_mu", "nsf"):
        arguments["chunk"] = int(chunk)
    if guided or method in ("morf", "plain_y", "plain_mu"):
        arguments["n_steps"] = int(steps)
    if guided:
        arguments["variant"] = method.rsplit("_", 1)[1]
    if method == "ensemble":
        arguments["sampling"] = "iid"
    result = model.sample_posterior(observations, **arguments).coefficients
    if result.ndim != 3 or result.shape[:2] != (len(observations), int(n_samples)):
        raise ValueError("Sampler returned the wrong event/draw dimensions")
    if not torch.isfinite(result).all():
        raise FloatingPointError("Non-finite posterior coefficients")
    return result
