"""Publication plotting style."""

import matplotlib.pyplot as plt
import numpy as np
import scienceplots  # noqa: F401

SINGLE_COLUMN_WIDTH = 3.5
DOUBLE_COLUMN_WIDTH = 7.0
M = {
    "morf": {"color": "#d62728", "ls": "-", "marker": "D"},
    "morf_noda": {"color": "#e8938c", "ls": "--", "marker": "o"},
}


def apply_style(font_size: float = 8.5) -> None:
    """Apply the common publication style."""
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {
            "font.family": "Times New Roman",
            "font.size": font_size,
            "axes.titlesize": font_size + 0.5,
            "legend.fontsize": font_size - 1.0,
        }
    )


def apply_field_style() -> None:
    """Apply the style used by the full-field reconstruction panel."""
    plt.style.use(["science", "no-latex"])
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "figure.figsize": (DOUBLE_COLUMN_WIDTH, 2.6),
            "font.size": 9,
        }
    )


def bar_offsets(count: int, group_width: float = 0.82) -> tuple[np.ndarray, float]:
    """Return centered offsets and bar width for a grouped category."""

    width = group_width / max(count, 1)
    offsets = (np.arange(count) - (count - 1) / 2) * width
    return offsets, width * 0.94


def bar_series(
    ax,
    x: np.ndarray,
    values: list[float] | np.ndarray,
    width: float,
    color: str,
    label: str | None = None,
    filled: bool = True,
    alpha_solid: float = 0.9,
) -> None:
    """Draw one filled or hatched series of grouped bars."""
    if filled:
        ax.bar(
            x,
            values,
            width=width,
            color=color,
            alpha=alpha_solid,
            label=label,
            edgecolor="white",
            lw=0.3,
            zorder=2,
        )
    else:
        ax.bar(
            x,
            values,
            width=width,
            color=color,
            alpha=0.42,
            hatch="///",
            edgecolor=color,
            lw=0.5,
            label=label,
            zorder=2,
        )
