"""Render recurrent-history ACE and across-history sample standard deviations."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .export import save_figure
from .plots import _format_metric_axes, domain_label, draw_sd
from .style import M, apply_style

STYLES = {
    "pooled": ("#1b9e77", "o", "Pooled"),
    "rolling": ("#d95f02", "s", "Recency (known dwell)"),
    "state_labelled": ("#377eb8", "^", "State-labelled oracle"),
    "hsmm": ("#984ea3", "D", "HSMM"),
}


def render(data, output, *, paper_data=False):
    frame = pd.DataFrame(data)
    states = frame["state"].unique()
    apply_style(8.5)
    figure, panels = plt.subplots(1, len(states), figsize=(7, 3.35), sharey=True, squeeze=False)
    axes = panels[0]
    legend = {}
    for axis, state in zip(axes, states):
        rows = frame[frame["state"] == state]
        history = rows[rows["arm"].isin(STYLES)]
        grid = np.sort(history["M_occurrences"].unique())
        seeds = sorted(history["day_seed"].unique())
        # Offset the realizations by rank, independently of the numeric seed IDs.
        offsets = np.linspace(-0.0375, 0.0375, len(seeds)) if len(seeds) > 1 else [0]
        jitter = dict(zip(seeds, np.exp2(offsets)))
        for arm, (color, marker, label) in STYLES.items():
            subset = history[history["arm"] == arm]
            if subset.empty:
                continue
            groups = subset.groupby("M_occurrences")["ACE_M"]
            means = groups.mean()
            axis.scatter(subset["M_occurrences"] * subset["day_seed"].map(jitter),
                         subset["ACE_M"], s=8, color=color, alpha=0.25, linewidths=0)
            axis.plot(means.index, means, color=color, marker=marker, ms=3.8, lw=1.1, label=label)
            draw_sd(axis, means.index, means, groups.std(), ecolor=color, capsize=2, elinewidth=1.1)
        for arm, label, color, ls in (
            ("base", "Base MoRF", M["morf_noda"]["color"], "--"),
            ("full_context", "Per-state full-context reference", "black", ":"),
        ):
            ref = rows[rows["arm"] == arm]
            if arm == "full_context":
                size = ref.iloc[0].get("context_size", 1500 if paper_data else None)
                if pd.notna(size):
                    label = f"Per-state {int(size)}-context reference"
            axis.axhline(ref.iloc[0]["ACE_M"], color=color, ls=ls, lw=0.9, label=label)
        axis.set_xscale("log", base=2)
        axis.set_xlim(grid.min() / 1.22, grid.max() * 1.22)
        axis.set_xticks(grid, [str(n) for n in grid])
        axis.minorticks_off()
        axis.set_xlabel(r"Scheduled occurrences per state $n_{\rm occ}$")
        axis.set_ylabel(f"{domain_label(state)}: Moment-field ACE")
        durations = None
        if "dwell_minutes" in history:
            per_count = history.groupby("M_occurrences")["dwell_minutes"]
            if per_count.nunique().eq(1).all():
                durations = per_count.first().reindex(grid)
        elif paper_data:
            durations = 160 / grid
        if durations is not None:
            top = axis.secondary_xaxis("top")
            top.set_xscale("log", base=2)
            top.set_xticks(grid, [f"{m:g}" for m in durations])
            top.minorticks_off()
            top.set_xlabel("State dwell duration (min)", fontsize=7.3, labelpad=2)
            top.tick_params(labelsize=7.3, pad=1)
        axis.tick_params(labelsize=8, labelleft=True)
        axis.grid(axis="y", color=".90", lw=0.45)
        handles, labels = axis.get_legend_handles_labels()
        legend.update(zip(labels, handles))
    figure.legend(legend.values(), legend.keys(), loc="lower center", bbox_to_anchor=(0.5, 0.025),
                  ncol=3, frameon=False, fontsize=7.1, columnspacing=1.5)
    # A sample SD can extend below zero even though ACE itself is nonnegative.
    if all(axis.dataLim.ymin >= 0 for axis in axes):
        axes[0].set_ylim(bottom=0)
    figure.tight_layout(rect=(0, 0.19, 1, 1), pad=0.6, w_pad=2)
    bounds = _format_metric_axes(axes, ace_axes=axes)
    save_figure(figure, output, dpi=300, facecolor="white", bbox_inches=bounds)
    plt.close(figure)
