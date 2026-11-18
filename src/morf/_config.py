from dataclasses import asdict


def restore_config(config_type, saved, overrides):
    """Restore fitted settings and apply explicit sampling defaults."""
    if overrides is None:
        return config_type(**saved)
    values = asdict(overrides) if isinstance(overrides, config_type) else overrides
    for key, value in values.items():
        if key not in saved:
            raise ValueError(f"Unknown {config_type.__name__} setting: {key}")
        if key not in {"seed", "chunk", "n_steps", "n_samples"} and saved[key] != value:
            raise ValueError(f"{key} differs from the fitted {config_type.__name__}")
    return config_type(**{**saved, **values})
