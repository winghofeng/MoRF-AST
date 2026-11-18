"""Pure renderers for the manuscript's numerical figures."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullLocator, ScalarFormatter

from . import style
from .export import data_bounds, save_figure

DOMAINS = ("U0", "O_HF", "O_HD", "O_DSH", "O_LH", "O_LD", "O_DS", "O_BA", "O_LM")
MODELS = (
    ("morf", "MoRF", "#d62728"),
    ("ensemble", "DE", "#9467bd"),
    ("mixture", "GMR", "#8c564b"),
    ("gaussian", "LG-POD", "#444444"),
    ("nsf", "NSF", "#2878b5"),
    ("plain_y", "Direct CFM ($y$)", "#5975a4"),
    ("plain_mu", "Direct CFM ($\\mu_G$)", "#1b9e77"),
    ("guidance_qd", "Guidance (QD)", "#bcbd22"),
    ("guidance_ld", "Guidance (LD)", "#cf7734"),
)
METRIC_DISPLAY = {"nCRPS_M": (1, 2), "ACE_M": (100, 2)}


def domain_label(domain):
    return domain.replace("_", "-")


def ordered_domains(values):
    observed = dict.fromkeys(values)
    return [d for d in DOMAINS if d in observed] + [d for d in observed if d not in DOMAINS]


def model_styles(rows):
    methods = dict.fromkeys(r["method"] for r in rows)
    known = {m for m, _, _ in MODELS}
    return [s for s in MODELS if s[0] in methods] + [
        (m, m, f"C{i % 10}") for i, m in enumerate(methods) if m not in known
    ]


def metric_limits(axis, paper_data, limits, ticks, labels=None, dimension="y"):
    """Keep manuscript ticks when they cover the observations and uncertainty bars."""
    if not paper_data:
        axis.autoscale(enable=True, axis=dimension)
        if dimension == "y" and axis.get_yscale() == "log":
            low, high = axis.get_ylim()
            if high / low < 10:
                axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
                axis.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.4g}"))
        return
    dim = 0 if dimension == "x" else 1
    siblings = getattr(axis, f"get_shared_{dimension}_axes")().get_siblings(axis)
    bounds = [data_bounds(a)[dim] for a in siblings]
    low, high = min(b[0] for b in bounds), max(b[1] for b in bounds)
    if low >= limits[0] and high <= limits[1]:
        getattr(axis, f"set_{dimension}ticks")(ticks, labels)
        getattr(axis, f"set_{dimension}lim")(*limits)
    else:
        axis.autoscale(enable=True, axis=dimension)


def draw_sd(axis, x, means, sd, **kwargs):
    sd = np.asarray(sd, dtype=float)
    present = np.isfinite(sd)
    if present.any():
        axis.errorbar(np.asarray(x)[present], np.asarray(means)[present],
                      yerr=sd[present], fmt="none", **kwargs)


def _format_metric_axes(axes, ace_axes):
    """Format metric ticks and ACE percentages."""
    figure = axes[0].figure
    original_dpi = figure.dpi
    figure.set_dpi(300)
    figure.canvas.draw()
    bounds = figure.get_tightbbox(figure.canvas.get_renderer()).padded(
        plt.rcParams["savefig.pad_inches"]
    )
    positions = [
        axis.transAxes.inverted().transform(
            axis.yaxis.label.get_transform().transform(axis.yaxis.label.get_position())
        )
        for axis in axes
    ]
    figure.set_dpi(original_dpi)
    for axis, position in zip(axes, positions):
        scale = 100 if axis in ace_axes else 1
        if scale == 100:
            axis.set_ylabel(axis.get_ylabel() + " (%)")
        axis.yaxis.set_label_coords(*position)
        axis.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _, scale=scale: f"{scale * value:.6g}")
        )
    return bounds


def fig03(data, output, *, paper_data=False):
    domains = ordered_domains(r["domain"] for r in data)
    models = model_styles(data)
    points = {(r["domain"], r["method"], r["arm"]): r for r in data}
    style.apply_style(8)
    plt.rcParams.update({"hatch.linewidth": 0.35, "axes.labelsize": 8, "savefig.bbox": None})
    figure, axes = plt.subplots(1, 2, figsize=(style.DOUBLE_COLUMN_WIDTH, 3.0))
    x = np.arange(len(domains))
    offsets, width = style.bar_offsets(2 * len(models), group_width=0.88)
    for axis, metric, label in zip(axes, ("nCRPS_M", "ACE_M"), ("nCRPS (%)", "ACE (%)")):
        scale, _ = METRIC_DISPLAY[metric]
        for index, (method, name, color) in enumerate(models):
            for arm_index, arm in enumerate(("base", "bures")):
                series_index = index * 2 + arm_index
                rows = [points[d, method, arm] for d in domains]
                means = [r[metric + "_mean"] * scale for r in rows]
                style.bar_series(
                    axis,
                    x + offsets[series_index],
                    means,
                    width,
                    color,
                    label=name + (" + AST" if arm_index else ""),
                    filled=bool(arm_index),
                )
                draw_sd(axis, x + offsets[series_index], means,
                        np.asarray([r.get(metric + "_sd") for r in rows], dtype=float) * scale,
                        ecolor=".15", elinewidth=0.45, capsize=0.8, capthick=0.45, zorder=5)
        axis.set_xticks(
            x, [domain_label(domain) for domain in domains], rotation=45, ha="right", fontsize=7
        )
        axis.xaxis.set_minor_locator(NullLocator())
        axis.set_xlim(-0.55, len(domains) - 0.45)
        axis.set_xlabel("Target domain", labelpad=2)
        axis.set_ylabel(label)
        axis.grid(axis="y", color=".9", linewidth=0.4, zorder=0)
        if domains[0] == "U0" and len(domains) > 1:
            axis.axvline(0.5, color=".65", linewidth=0.6)
    metric_limits(axes[0], paper_data, (0, 12.5), np.arange(0, 13, 2))
    metric_limits(axes[1], paper_data, (0, 20), np.arange(0, 21, 5))
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=min(5, len(models)),
        frameon=False,
        fontsize=7,
        columnspacing=1.4,
        handlelength=1.8,
        bbox_to_anchor=(0.5, 0.045),
    )
    figure.subplots_adjust(
        left=0.075,
        right=0.99,
        top=0.975,
        bottom=0.34,
        wspace=0.28,
    )
    save_figure(figure, output, dpi=600, facecolor="white")
    plt.close(figure)


def fig04(data, output, *, paper_data=False):
    points = data["points"]
    all_domains = ordered_domains(r["domain"] for r in points)
    domains = [d for d in all_domains if d.startswith("O_")] or all_domains
    models = model_styles(points)
    endpoints = {(r["domain"], r["method"], r["arm"]): r for r in points}
    routing = {d: (r["variance_scale"], r["action"]) for d, r in data["routing"].items()}
    counts = set()
    style.apply_style(8)
    plt.rcParams["savefig.bbox"] = None
    figure, axis = plt.subplots(figsize=(style.DOUBLE_COLUMN_WIDTH, 4.8))
    offsets = np.linspace(-0.3, 0.3, len(models)) if len(models) > 1 else [0]
    for index, domain in enumerate(domains):
        for (method, _, color), offset in zip(models, offsets):
            y = index + offset
            for arm, marker, filled in (("base", "o", False), ("bures", "D", True)):
                row = endpoints[domain, method, arm]
                value, sd, n_seeds = row["SCE_pp"], row["SD_pp"], row["n_seeds"]
                if sd is not None:
                    counts.add(n_seeds)
                    axis.errorbar(
                        value,
                        y,
                        xerr=sd,
                        fmt="none",
                        ecolor=color,
                        elinewidth=0.6,
                        capsize=1.4,
                        capthick=0.6,
                        alpha=0.75,
                        zorder=2,
                    )
                axis.plot(
                    value,
                    y,
                    marker=marker,
                    markersize=3.6,
                    linestyle="none",
                    markerfacecolor=color if filled else "white",
                    markeredgecolor=color,
                    markeredgewidth=0.7,
                    zorder=4,
                )
            base, ast = (endpoints[domain, method, arm]["SCE_pp"] for arm in ("base", "bures"))
            if abs(ast - base) > 1e-12:
                axis.annotate(
                    "",
                    xy=(ast, y),
                    xytext=(base, y),
                    zorder=3,
                    arrowprops={
                        "arrowstyle": "-|>",
                        "color": color,
                        "lw": 0.8,
                        "mutation_scale": 6,
                        "shrinkA": 3,
                        "shrinkB": 3,
                    },
                )
    axis.set_yticks(
        np.arange(len(domains)),
        [f"{domain_label(d)}  ({routing[d][0]:.2f}; {routing[d][1]})"
         if d in routing else domain_label(d) for d in domains],
    )
    axis.set_ylim(len(domains) - 0.5, -0.5)
    axis.yaxis.set_minor_locator(NullLocator())
    axis.tick_params(axis="y", labelsize=7.5)
    axis.set_ylabel("Target domain ($\\widehat{\\alpha}_v$; routing)", labelpad=6)
    axis.set_xlabel("Mean signed coverage error (percentage points)")
    for boundary in np.arange(len(domains) - 1) + 0.5:
        axis.axhline(boundary, color=".75", lw=0.6, zorder=0)
    axis.axvline(0, color=".3", ls=":", lw=0.8, zorder=1)
    axis.grid(axis="x", color=".90", lw=0.45, zorder=0)
    metric_limits(axis, paper_data, (-12, 20), np.arange(-10, 21, 5), dimension="x")
    lower, upper = axis.get_xlim()
    for edge, label in ((min(0, lower), "Undercoverage"), (max(0, upper), "Overcoverage")):
        if abs(edge) > 0.12 * (upper - lower):
            axis.text(edge / 2, 1.02, label, transform=axis.get_xaxis_transform(),
                      ha="center", fontsize=7.5)
    handles = [Line2D([], [], color=color, lw=1.2, label=label) for _, label, color in models]
    handles.extend(
        [
            Line2D(
                [],
                [],
                color=".25",
                marker="o",
                markerfacecolor="white",
                linestyle="none",
                markersize=3.6,
                label="Base",
            ),
            Line2D(
                [], [], color=".25", marker="D", linestyle="none", markersize=3.6, label="+ AST"
            ),
        ]
    )
    figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.57, 0.045),
        ncol=7,
        frameon=False,
        fontsize=7,
        handlelength=1.3,
        columnspacing=1.1,
        handletextpad=0.4,
    )
    figure.text(
        0.57, 0.015, "E: expansion     C: contraction     I: identity", ha="center", fontsize=7
    )
    if counts:
        caption = "Bars: ±1 training SD"
        if len(counts) == 1:
            caption += f" ({counts.pop()} seeds)"
        if any(m == "gaussian" for m, _, _ in models):
            caption += "   LG-POD: deterministic reference"
        figure.text(
            0.57,
            0.034,
            caption,
            ha="center",
            fontsize=6.5,
        )
    figure.subplots_adjust(left=0.235, right=0.985, bottom=0.175, top=0.95)
    save_figure(figure, output, dpi=600, facecolor="white")
    plt.close(figure)


def fig06(data, output, *, paper_data=False):
    COUNTS = sorted({r["N"] for r in data})
    points = {(r["N"], r["method"]): r for r in data}
    definitions = (
        ("morf", "MoRF", "#d62728", "D", "-"),
        ("plain_y", "Direct CFM ($y$)", "#5975a4", "o", ":"),
        ("plain_mu", "Direct CFM ($\\mu_G$)", "#1b9e77", "s", "--"),
        ("gaussian", "LG-POD", "#444444", "^", "-."),
    )
    style.apply_style(8)
    plt.rcParams["savefig.bbox"] = None
    figure, axis = plt.subplots(figsize=(style.SINGLE_COLUMN_WIDTH, 2.55))
    for method, label, color, marker, ls in definitions:
        counts = [n for n in COUNTS if (n, method) in points]
        if not counts:
            continue
        rows = [points[n, method] for n in counts]
        means = [r["NRMSE_percent"] for r in rows]
        axis.plot(
            counts,
            means,
            color=color,
            marker=marker,
            ls=ls,
            lw=1.05,
            ms=3.2,
            mfc="white" if method == "gaussian" else color,
            mew=0.8,
            label=label,
            zorder=2 if method == "gaussian" else 3,
        )
        if method != "gaussian":
            draw_sd(axis, counts, means, [r.get("NRMSE_SD_percent") for r in rows],
                    ecolor=color, elinewidth=0.8, capsize=2.8, capthick=0.75, zorder=4)
    axis.set_xscale("log", base=2)
    axis.set_xticks(COUNTS, [f"{n / 1000:g}k" if n >= 1000 else str(n) for n in COUNTS])
    axis.xaxis.set_minor_locator(NullLocator())
    axis.set_xlim(min(COUNTS) / 1.13, max(COUNTS) * 1.13)
    if data_bounds(axis)[1][0] > 0:
        axis.set_yscale("log")
    metric_limits(axis, paper_data, (5, 110), [5, 10, 20, 50, 100])
    if paper_data:
        axis.yaxis.set_major_formatter(ScalarFormatter())
    axis.yaxis.set_minor_formatter(plt.NullFormatter())
    axis.set_xlabel("Source-training events, $N$")
    axis.set_ylabel("NRMSE (%)")
    axis.grid(which="major", color=".9", lw=0.45)
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=2,
        frameon=False,
        fontsize=6.5,
        columnspacing=1,
        handlelength=1.7,
        bbox_to_anchor=(0.54, 0.04),
    )
    figure.subplots_adjust(left=0.15, right=0.98, bottom=0.35, top=0.975)
    save_figure(figure, output, dpi=600, facecolor="white")
    plt.close(figure)


def fig07(data, output, *, paper_data=False):
    table = {(r["domain"], r["method"], r["arm"]): r for r in data}
    domains = ordered_domains(r["domain"] for r in data)
    definitions = (
        ("morf", "base", "MoRF", "#d62728", False),
        ("morf", "bures", "MoRF + AST", "#d62728", True),
        ("gaussian", "base", "LG-POD", "#444444", True),
        ("guidance_qd", "base", "Guidance (QD)", "#bcbd22", True),
        ("guidance_ld", "base", "Guidance (LD)", "#bcbd22", False),
    )
    measured = {(r["method"], r["arm"]) for r in data}
    definitions = [s for s in definitions if s[:2] in measured]
    style.apply_style(8)
    plt.rcParams.update({"savefig.bbox": None, "hatch.linewidth": 0.35})
    figure, axes = plt.subplots(1, 2, figsize=(style.DOUBLE_COLUMN_WIDTH, 2.8))
    x = np.arange(len(domains))
    offsets, width = style.bar_offsets(len(definitions), group_width=0.78)
    for axis, metric, label in zip(axes, ("nCRPS_M", "ACE_M"), ("nCRPS (%)", "ACE (%)")):
        scale, _ = METRIC_DISPLAY[metric]
        for index, (method, arm, name, color, filled) in enumerate(definitions):
            style.bar_series(
                axis,
                x + offsets[index],
                [float(table[d, method, arm][metric]) * scale for d in domains],
                width,
                color,
                label=name,
                filled=filled,
            )
        axis.set_xticks(
            x, [domain_label(domain) for domain in domains], rotation=45, ha="right", fontsize=7
        )
        axis.xaxis.set_minor_locator(NullLocator())
        axis.set_xlim(-0.55, len(domains) - 0.45)
        axis.set_xlabel("Evaluation domain", labelpad=2)
        axis.set_ylabel(label)
        axis.grid(axis="y", color=".9", lw=0.45, zorder=0)
        if domains[0] == "U0" and len(domains) > 1:
            axis.axvline(0.5, color=".65", linewidth=0.6)
    metric_limits(axes[0], paper_data, (0, 12.5), np.arange(0, 13, 2))
    metric_limits(axes[1], paper_data, (0, 16), np.arange(0, 17, 4))
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=7,
        columnspacing=1.3,
        handlelength=1.8,
        bbox_to_anchor=(0.53, 0.005),
    )
    figure.subplots_adjust(left=0.07, right=0.985, bottom=0.32, top=0.975, wspace=0.25)
    save_figure(figure, output, dpi=600, facecolor="white")
    plt.close(figure)


def fig08(data, output, *, paper_data=False):
    domains = ordered_domains(r["domain"] for r in data)
    table = {(r["domain"], r["arm"]): r for r in data}
    mean_specs = (
        ("base", "MoRF", "#d62728", False),
        ("mean_preserving", "Mean-preserving (Bures)", "#d62728", True),
        ("gaussian_mean", "Gaussian mean", "#ff7f0e", True),
        ("rotated_mean", "Rotated mean shift", "#bcbd22", True),
        ("hybrid_mean", "Hybrid mean shift", "#9467bd", True),
    )
    map_specs = (
        ("base", "MoRF", "#d62728", False),
        ("bures", "Bures", "#d62728", True),
        ("cholesky", "Cholesky", "#2878b5", True),
        ("scalar", "Scalar", "#ff7f0e", True),
        ("diagonal", "Diagonal", "#2ca02c", True),
        ("base_ensemble", "Base-ensemble", "#777777", False),
        ("tr_coscale", "Truncation-aware", "#9467bd", True),
    )
    style.apply_style(8)
    plt.rcParams.update({"savefig.bbox": None, "hatch.linewidth": 0.35})
    figure, axes = plt.subplots(2, 2, figsize=(style.DOUBLE_COLUMN_WIDTH, 5.4))
    x = np.arange(len(domains))
    for row_index, specs in enumerate((mean_specs, map_specs)):
        specs = [s for s in specs if any(r["arm"] == s[0] for r in data)]
        offsets, width = style.bar_offsets(len(specs), group_width=0.86)
        for col, metric in enumerate(("nCRPS_M", "ACE_M")):
            axis = axes[row_index, col]
            scale, _ = METRIC_DISPLAY[metric]
            for index, (arm, name, color, filled) in enumerate(specs):
                style.bar_series(
                    axis,
                    x + offsets[index],
                    [float(table[d, arm][metric]) * scale for d in domains],
                    width,
                    color,
                    label=name,
                    filled=filled,
                )
            axis.set_xticks(
                x, [domain_label(domain) for domain in domains], rotation=45, ha="right", fontsize=7
            )
            axis.xaxis.set_minor_locator(NullLocator())
            axis.set_xlim(-0.55, len(domains) - 0.45)
            axis.set_xlabel("Evaluation domain", labelpad=2)
            axis.set_ylabel(
                ("Mean update\n" if row_index == 0 else "Spread update\n") + "nCRPS (%)"
                if col == 0
                else "ACE (%)"
            )
            axis.grid(axis="y", color=".9", lw=0.45, zorder=0)
            if domains[0] == "U0" and len(domains) > 1:
                axis.axvline(0.5, color=".65", linewidth=0.6)
    for axis, maximum, ticks in zip(
        axes.flat,
        (9, 20, 6.5, 30),
        (np.arange(0, 10, 2), np.arange(0, 21, 5), np.arange(0, 7, 2), np.arange(0, 31, 10)),
    ):
        metric_limits(axis, paper_data, (0, maximum), ticks)
    for row_index, anchor, columns in ((0, 0.535, 3), (1, 0.008, 4)):
        handles, labels = axes[row_index, 0].get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="lower center",
            ncol=columns,
            frameon=False,
            fontsize=6.5,
            columnspacing=1.3,
            handlelength=1.8,
            bbox_to_anchor=(0.54, anchor),
        )
    figure.subplots_adjust(left=0.085, right=0.99, bottom=0.175, top=0.985, hspace=0.8, wspace=0.28)
    save_figure(figure, output, dpi=600, facecolor="white")
    plt.close(figure)


def fig09(data, output, *, paper_data=False):
    scales = sorted(data["scales"])
    points = data["gate_curves"]
    style.apply_style(8)
    plt.rcParams.update({"savefig.bbox": None, "mathtext.fontset": "stix"})
    figure = plt.figure(figsize=(style.SINGLE_COLUMN_WIDTH, 2.65))
    left = figure.add_axes([0.16, 0.3, 0.815, 0.665])
    left.set_xscale("log", base=2)
    if min(scales) <= 1 <= max(scales):
        left.axvspan(0.978, 1.022, color=".93", zorder=0)
        left.text(1, 82, "No shift", ha="center", fontsize=6.8, color=".35")
    series = (
        ("ordinary", "Ordinary", "#2878b5", "o", "-"),
        ("corrected", "Truncation-corrected", "#d62728", "D", "--"),
    )
    for estimator, label, color, marker, linestyle in series:
        by_scale = {r["scale"]: r for r in points[estimator]}
        records = [by_scale[scale] for scale in scales]
        values = np.array([r["rate"] * 100 for r in records])
        limits = np.array([r["wilson95"] for r in records]) * 100
        left.errorbar(
            scales,
            values,
            yerr=np.array([values - limits[:, 0], limits[:, 1] - values]),
            label=label,
            color=color,
            linestyle=linestyle,
            linewidth=0.85,
            marker=marker,
            markersize=4.1 if estimator == "ordinary" else 3.2,
            markerfacecolor="white" if estimator == "ordinary" else color,
            markeredgewidth=0.8,
            capsize=2,
            capthick=0.6,
            elinewidth=0.65,
        )
    left.set_xlim((0.46, 2.17) if paper_data else (min(scales) / 1.085, max(scales) * 1.085))
    left.set_ylim(-5, 108)
    left.set_xticks(scales, [f"{value:g}" for value in scales])
    left.xaxis.set_minor_locator(NullLocator())
    left.set_yticks(np.arange(0, 101, 20))
    left.set_xlabel("True variance scale, $\\alpha$", labelpad=3)
    left.set_ylabel("Gate activation (%)", labelpad=3)
    left.grid(axis="y", color=".90", linewidth=0.45)
    for method, scale, offset, color in (
        ("ordinary", 1, (5, 2), "#2878b5"),
        ("corrected", 1, (5, 6), "#d62728"),
        ("corrected", .8, (8, 10), "#d62728"),
    ):
        record = next((r for r in points[method] if r["scale"] == scale), None)
        if record is not None:
            rate = 100 * record["rate"]
            left.annotate(f"{rate:g}%", (scale, rate), xytext=offset,
                          textcoords="offset points", color=color, fontsize=7)
    handles, labels = left.get_legend_handles_labels()
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.55, 0.015),
        ncol=1,
        fontsize=7.3,
        frameon=False,
        handlelength=2.0,
        labelspacing=0.3,
    )
    save_figure(figure, output, dpi=600, facecolor="white")
    plt.close(figure)


def figS2(data, output, *, paper_data=False):
    style.apply_style(8)
    plt.rcParams.update({"savefig.bbox": None, "mathtext.fontset": "stix"})
    diagnostic_domains = data["figure_domains"]
    groups = [d.split("_", 1)[0] for d in diagnostic_domains]
    group_boundaries = [i - 0.5 for i in range(1, len(groups)) if groups[i] != groups[i - 1]]
    matrix = np.asarray(data["values_percent"])
    vmax = max(100, float(matrix.max())) if paper_data else float(matrix.max()) or 1.0
    gate_flags = [data["gate_active"][d] for d in diagnostic_domains]
    domain_rows = {d: {"alpha_v": data["transport_scale_alpha_v"][d]} for d in diagnostic_domains}
    keys = ("f_mu", "r2_v", "rshape_v")
    reference = data["source_history_quantiles_unscaled"]
    performance = data["performance"]
    figure = plt.figure(figsize=(style.DOUBLE_COLUMN_WIDTH, 4.7))
    axis_left, axis_width = (0.13, 0.71)
    right = figure.add_axes([axis_left, 0.625, axis_width, 0.22])
    artist = right.imshow(
        matrix, cmap="Blues", vmin=0, vmax=vmax, aspect="auto", interpolation="nearest"
    )
    for row_index in range(3):
        for col_index in range(len(diagnostic_domains)):
            value = matrix[row_index, col_index]
            right.text(
                col_index,
                row_index,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=7,
                color="white" if value >= 0.6 * vmax else "#182c3b",
            )
    right.set_xticks(range(len(diagnostic_domains)))
    right.tick_params(labelbottom=False)
    right.set_yticks(
        range(3),
        ["Mean\n" + "$f_\\mu$", "Moment\n" + "$r_{2,v}$", "Shape\n" + "$r_{\\mathrm{shape},v}$"],
        fontsize=7.5,
    )
    right.set_xticks(np.arange(-0.5, len(diagnostic_domains)), minor=True)
    right.set_yticks(np.arange(-0.5, 3), minor=True)
    right.grid(which="minor", color="white", linewidth=0.7)
    right.tick_params(which="both", length=0, top=False, right=False, pad=3)
    for boundary in group_boundaries:
        right.axvline(boundary, color=".35", linewidth=0.7)
    for spine in right.spines.values():
        spine.set_visible(False)
    strip = figure.add_axes([axis_left, 0.855, axis_width, 0.105])
    strip.set_xlim(-0.5, len(diagnostic_domains) - 0.5)
    strip.set_ylim(0, 1)
    for index, active in enumerate(gate_flags):
        strip.plot(
            index,
            0.78,
            marker="o",
            markersize=3.6,
            markeredgewidth=0.7,
            markeredgecolor=".25",
            markerfacecolor=".25" if active else "white",
        )
        strip.text(
            index,
            0.12,
            f"{float(domain_rows[diagnostic_domains[index]]['alpha_v']):.2f}",
            ha="center",
            va="center",
            fontsize=7,
        )
    strip.text(
        -0.028, 0.78, "Gate", ha="right", va="center", transform=strip.transAxes, fontsize=7.5
    )
    strip.text(
        -0.028,
        0.12,
        "$\\widehat{\\alpha}_v$",
        ha="right",
        va="center",
        transform=strip.transAxes,
        fontsize=7.5,
    )
    controlled = [d.startswith("C_") for d in diagnostic_domains]
    start = 0
    for stop in range(1, len(controlled) + 1):
        if stop < len(controlled) and controlled[stop] == controlled[start]:
            continue
        members = diagnostic_domains[start:stop]
        if controlled[start]:
            label = "Controlled domains"
        elif all(d == "U0" or d.startswith("O_") for d in members):
            label = " + ".join(s for s, present in (
                ("U0", "U0" in members), ("Operational domains", any(d.startswith("O_") for d in members))
            ) if present)
        else:
            label = "Target domains"
        strip.text((start + stop - 1) / 2, 1.15, label, ha="center", va="center", fontsize=7.5)
        start = stop
    for boundary in group_boundaries:
        strip.axvline(boundary, color=".65", linewidth=0.5)
    strip.set_axis_off()
    figure.text(0.015, 0.94, "(a)", fontsize=8)
    figure.legend(
        [
            Line2D([], [], marker="o", markersize=3.4, linestyle="none", color=".25"),
            Line2D(
                [],
                [],
                marker="o",
                markersize=3.4,
                linestyle="none",
                color=".25",
                markerfacecolor="white",
            ),
        ],
        ["On", "Off"],
        ncol=2,
        frameon=False,
        fontsize=6.8,
        bbox_to_anchor=(0.931, 0.953),
        loc="upper center",
        handletextpad=0.35,
        columnspacing=0.7,
    )
    reference_axis = figure.add_axes([0.858, 0.625, 0.14, 0.22])
    reference_axis.set_xlim(0, 1)
    reference_axis.set_ylim(2.5, -0.5)
    for index, key in enumerate(keys):
        lo, _, hi = np.array(reference[key]) * 100
        reference_axis.text(
            0.5, index, f"{lo:.2f}–{hi:.2f}", fontsize=7, ha="center", va="center", color=".3"
        )
    reference_axis.text(
        0.5,
        1.04,
        "Source history\n95% range (%)",
        transform=reference_axis.transAxes,
        ha="center",
        va="bottom",
        fontsize=7,
        color=".3",
    )
    reference_axis.set_axis_off()
    color_axis = figure.add_axes([0.875, 0.565, 0.105, 0.015])
    colorbar = figure.colorbar(artist, cax=color_axis, orientation="horizontal", ticks=[0, vmax / 2, vmax])
    colorbar.ax.tick_params(labelsize=6.5, length=2, pad=1)
    colorbar.ax.xaxis.set_minor_locator(NullLocator())
    colorbar.set_label("Magnitude (%)", fontsize=7, labelpad=1)
    for index, (metric, ypos, ylim, ticks, ylabel) in enumerate(
        (
            ("ACE_M", 0.342, (-13.5, 3.1), [-12, -9, -6, -3, 0, 3], "$\\Delta$ACE (pp)"),
            (
                "nCRPS_M",
                0.103,
                (-0.155, 0.115),
                [-0.15, -0.1, -0.05, 0, 0.05, 0.1],
                "$\\Delta$nCRPS (pp)",
            ),
        )
    ):
        axis = figure.add_axes([axis_left, ypos, axis_width, 0.195])
        values = performance[metric]["delta_percentage_points"]
        axis.axhline(0, color=".35", linewidth=0.6)
        for col, value in enumerate(values):
            color = "#2878b5" if value < 0 else "#c14c43" if value > 0 else ".4"
            axis.vlines(col, min(0, value), max(0, value), colors=color, linewidth=1.4)
            axis.plot(
                col,
                value,
                marker="o",
                color=color,
                markersize=3.5,
                markerfacecolor=color if gate_flags[col] else "white",
                markeredgewidth=0.8,
            )
        axis.set_xlim(-0.5, len(diagnostic_domains) - 0.5)
        metric_limits(axis, paper_data, ylim, ticks)
        axis.set_ylabel(ylabel, labelpad=4)
        axis.set_xticks(
            range(len(diagnostic_domains)),
            [domain_label(domain) for domain in diagnostic_domains],
            rotation=55,
            ha="right",
            fontsize=7,
        )
        axis.xaxis.set_minor_locator(NullLocator())
        axis.tick_params(axis="both", which="both", top=False, right=False, labelsize=7)
        if index == 0:
            axis.tick_params(labelbottom=False)
        for boundary in np.arange(0.5, len(diagnostic_domains) - 1):
            axis.axvline(
                boundary,
                color=".65" if boundary in group_boundaries else ".93",
                linewidth=0.5,
                zorder=0,
            )
        axis.grid(axis="y", color=".92", linewidth=0.4)
        figure.text(0.015, ypos + 0.18, f"({chr(ord('b') + index)})", fontsize=8)
    figure.text(
        0.928,
        0.365,
        "MoRF + AST\nminus MoRF\n\nNegative =\nimprovement",
        fontsize=7,
        ha="center",
        va="center",
        linespacing=1.35,
    )
    save_figure(figure, output, dpi=600, facecolor="white")
    plt.close(figure)


def fig10(data, output, *, paper_data=False):
    DIMS = sorted({r["d"] for r in data["points"]})
    summaries = {(r["d"], r["truth"], r["arm"]): r for r in data["points"]}
    main_dimension = data.get("main_dimension", 192 if paper_data else None)
    projection = {int(k): v for k, v in data["projection"].items()}
    shared_mean = all(
        np.isclose(summaries[d, truth, "base"]["Mstar"], summaries[d, truth, "ast"]["Mstar"],
                   rtol=1e-8, atol=1e-12)
        for d in DIMS for truth in ("raw", "projected")
    )
    details = {"figure_size_inches": [7.0, 2.95]}
    style.apply_style(8)
    plt.rcParams.update({"savefig.bbox": None, "mathtext.fontset": "stix", "axes.linewidth": 0.65})
    figure, axes = plt.subplots(1, 3, figsize=details["figure_size_inches"])
    gray, red = ("#555555", "#d62728")
    for i, (axis, metric, ylabel) in enumerate(
        zip(axes, ("Mstar", "nCRPS_M", "ACE_M"), ("NRMSE (%)", "nCRPS (%)", "ACE (%)"))
    ):
        for truth, ls, filled in (("raw", "-", True), ("projected", "--", False)):
            for arm, label, color, marker in (
                ("base", "MoRF", gray, "o"),
                ("ast", "MoRF + AST", red, "D"),
            ):
                if metric == "Mstar" and arm == "ast" and shared_mean:
                    continue
                y = [
                    summaries[d, truth, arm][metric] * (100 if metric == "ACE_M" else 1)
                    for d in DIMS
                ]
                axis.plot(
                    DIMS,
                    y,
                    marker=marker,
                    ls=ls,
                    color=color,
                    lw=1.05,
                    ms=3.4,
                    mfc=color if filled else "white",
                    mew=0.8,
                    label=label + (", raw truth" if truth == "raw" else ", projected truth"),
                )
        if main_dimension in DIMS:
            axis.axvline(main_dimension, color=".7", lw=0.65, ls=":", zorder=0)
        pad = (max(DIMS) - min(DIMS) or max(DIMS)) / 16
        axis.set_xlim(min(DIMS) - pad, max(DIMS) + pad)
        axis.set_xticks(DIMS, [str(d) for d in DIMS])
        axis.xaxis.set_minor_locator(NullLocator())
        axis.tick_params(labelsize=7.1, axis="both")
        axis.tick_params(axis="x", top=False)
        axis.set_xlabel("POD dimension, $d$", labelpad=3)
        axis.set_ylabel(ylabel, labelpad=3)
        axis.grid(axis="y", color=".91", lw=0.45)
        axis.text(
            0.045, 0.965, f"({chr(97 + i)})", transform=axis.transAxes, va="top", fontsize=8.5
        )
    axes[0].plot(
        DIMS,
        [projection[d] for d in DIMS],
        "v:",
        color="#888888",
        ms=3.4,
        lw=1.0,
        mew=0.75,
        mfc="white",
        label="POD projection error",
    )
    metric_limits(axes[0], paper_data, (1.7, 10.9), [2, 4, 6, 8, 10])
    if shared_mean:
        axes[0].text(
            0.53,
            0.965,
            "Same MoRF / AST mean",
            transform=axes[0].transAxes,
            ha="center",
            va="top",
            fontsize=6.2,
        )
    metric_limits(axes[1], paper_data, (2.3, 4.6), [2.5, 3, 3.5, 4, 4.5], ["2.50", "3", "3.50", "4", "4.50"])
    metric_limits(axes[2], paper_data, (1.1, 7.8), [2, 4, 6])
    handles, labels = axes[1].get_legend_handles_labels()
    handles.append(axes[0].lines[-1])
    labels.append("POD projection error")
    order = [0, 2, 1, 3, 4]
    if main_dimension in DIMS:
        handles.append(Line2D([], [], color=".7", ls=":", lw=0.65))
        labels.append(f"Main setting ($d={main_dimension}$)")
        order.append(5)
    figure.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="lower center",
        bbox_to_anchor=(0.52, 0.018),
        frameon=False,
        ncol=3,
        fontsize=6.8,
        columnspacing=1.4,
        handlelength=2.4,
        labelspacing=0.6,
    )
    figure.subplots_adjust(left=0.064, right=0.991, bottom=0.31, top=0.965, wspace=0.34)
    save_figure(figure, output, dpi=600, facecolor="white")
    plt.close(figure)


def fig11(data, output, *, paper_data=False):
    order = np.argsort(data["context_grid"])
    grid = np.asarray(data["context_grid"])[order]
    domains = ordered_domains(data["alpha_v_sd"])
    means = np.asarray(data["ace_mean_percent"])[order]
    limits = np.asarray(data["ace_q025_q975_percent"])[:, order]
    sd = np.asarray([data["alpha_v_sd"][d] for d in domains], dtype=float)[:, order]
    base = data["base_ace_percent"]
    blocks = np.asarray(data["drawn_blocks"])[order]
    style.apply_style(8)
    plt.rcParams.update({"savefig.bbox": None, "mathtext.fontset": "stix", "axes.linewidth": 0.65})
    figure = plt.figure(figsize=(7, 3.45))
    left = figure.add_axes([0.08, 0.285, 0.395, 0.535])
    right = figure.add_axes([0.585, 0.285, 0.39, 0.535])
    red = "#d62728"
    band = None
    if data.get("context_repetitions", 2) > 1:
        band = left.fill_between(grid, *limits, color=red, alpha=0.15,
                                 linewidth=0, label="95% resampling range")
    (line,) = left.plot(
        grid, means, "D-", color=red, linewidth=1.1, markersize=3.4, label="MoRF + AST"
    )
    base_line = left.axhline(
        base, color="#777777", linestyle="--", linewidth=0.9, label="MoRF (base)"
    )
    left.set_ylabel("Moment-field ACE (%)", labelpad=4)
    if paper_data and min(means.min(), limits.min(), base) >= 2:
        left.set_ylim(2, max(4, base + 0.4, limits.max() + 0.1, means.max() + 0.1))
    left.text(
        0.96,
        0.93,
        f"{len(domains)}-domain mean",
        ha="right",
        va="top",
        transform=left.transAxes,
        fontsize=7.3,
    )
    handles = [line, band, base_line] if band is not None else [line, base_line]
    left.legend(
        handles,
        [h.get_label() for h in handles],
        loc="upper left",
        bbox_to_anchor=(-0.03, -0.22),
        ncol=2,
        fontsize=7,
        columnspacing=1.0,
        handlelength=1.8,
        labelspacing=0.55,
        frameon=False,
    )
    colors = (
        "#2878b5",
        "#e07b28",
        "#8473b7",
        "#369b78",
        "#5aa9bb",
        "#b75b86",
        "#8c654b",
        "#878c3b",
    )
    markers = ("o", "s", "^", "v", "D", "P", "X", ">")
    for i, domain in enumerate(domains):
        color, marker = colors[i % len(colors)], markers[i % len(markers)]
        right.plot(
            grid,
            sd[i],
            color=color,
            marker=marker,
            markersize=2.7,
            markeredgewidth=0.55,
            linewidth=0.8,
            alpha=0.85,
            label=domain_label(domain),
        )
    right.plot(
        grid,
        sd.mean(axis=0),
        "o-",
        color="#202020",
        linewidth=1.45,
        markersize=3.1,
        markerfacecolor="white",
        markeredgewidth=0.8,
        label=f"{len(domains)}-domain mean",
        zorder=10,
    )
    finite_sd = sd[np.isfinite(sd)]
    if not finite_sd.size:
        right.text(0.5, 0.5, "SD unavailable", ha="center", transform=right.transAxes)
        right.set_yticks([])
    elif finite_sd.min() > 0:
        right.set_yscale("log")
        metric_limits(right, paper_data, (0.003, 0.6), [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5],
                      [r"$5.00\times10^{-3}$", "0.01", "0.02", "0.05", "0.10", "0.20", "0.50"])
    right.yaxis.set_minor_locator(NullLocator())
    right.set_ylabel("Scale-estimate SD, $\\mathrm{SD}(\\widehat{\\alpha}_v)$", labelpad=3)
    right.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        ncol=3,
        frameon=False,
        fontsize=7,
        handlelength=1.5,
        columnspacing=1.25,
        labelspacing=0.5,
    )
    for i, axis in enumerate((left, right)):
        axis.set_xscale("log")
        axis.set_xlim(min(grid) / 1.25, max(grid) * 1.25)
        axis.set_xticks(grid, [str(n) for n in grid])
        axis.xaxis.set_minor_locator(NullLocator())
        axis.tick_params(axis="both", labelsize=7.4)
        axis.tick_params(axis="x", top=False)
        axis.set_xlabel("Target-context budget, $n_{\\rm ctx}$", labelpad=3)
        axis.grid(axis="y", color=".91", linewidth=0.45)
        top = axis.twiny()
        top.set_xscale("log")
        top.set_xlim(axis.get_xlim())
        top.set_xticks(grid, [str(n) for n in blocks])
        top.xaxis.set_minor_locator(NullLocator())
        top.tick_params(labelsize=7.4)
        top.set_xlabel("Drawn traffic-run blocks", fontsize=8, labelpad=5)
        figure.text(0.016 if i == 0 else 0.513, 0.935, f"({chr(97 + i)})", fontsize=9)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_figure(figure, output, dpi=600, facecolor="white")
    plt.close(figure)


def fig12(data, output, *, paper_data=False):
    apply_style, M = (style.apply_style, style.M)
    HALF_COLUMN_WIDTH = 2.7
    CANONICAL_SENSOR_COUNTS = counts = sorted({r["k"] for r in data})
    ARMS = ("morf_noda", "morf")
    rows = pd.DataFrame(data)
    means = {
        metric: rows.pivot(index="k", columns="arm", values=metric).reindex(counts)
        for metric in ("nCRPS_M", "ACE_M")
    }
    apply_style(6.3)
    plt.rcParams.update(
        {
            "legend.fontsize": 5.2,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.7,
            "ytick.major.width": 0.7,
            "savefig.bbox": None,
            "savefig.pad_inches": 0.0,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(HALF_COLUMN_WIDTH, 1.85), sharex=True)
    panels = (
        (axes[0], "nCRPS_M", "Moment-field nCRPS (%)", "(a) Normalized CRPS"),
        (axes[1], "ACE_M", "Moment-field ACE", "(b) Average coverage error"),
    )
    for ax, metric, ylabel, panel in panels:
        table = means[metric]
        for arm in ARMS:
            line_style = M[arm]
            ax.plot(
                counts,
                table[arm],
                color=line_style["color"],
                ls=line_style["ls"],
                marker=line_style["marker"],
                lw=0.95,
                ms=2.8,
                mfc="white" if arm == "morf_noda" else line_style["color"],
                mec=line_style["color"],
                mew=0.8,
                label="MoRF" if arm == "morf_noda" else "MoRF–AST",
                zorder=3,
            )
        ax.set_xticks(CANONICAL_SENSOR_COUNTS)
        ax.set_xticklabels([str(value) for value in CANONICAL_SENSOR_COUNTS])
        ax.set_ylabel(ylabel)
        ax.set_xlabel("Sensor locations $k$", labelpad=1.5)
        ax.grid(axis="y", color="0.9", lw=0.45, zorder=0)
        ax.set_title(panel)
    handles, labels = axes[0].get_legend_handles_labels()
    axes[0].legend(
        handles[::-1],
        labels[::-1],
        loc="best",
        frameon=False,
        handlelength=1.8,
        borderpad=0.2,
        labelspacing=0.3,
    )
    fig.tight_layout(pad=0.2, w_pad=0.25)
    fig.set_size_inches(7.0, 2.65)
    for axis in axes:
        axis.tick_params(labelsize=8)
        axis.xaxis.label.set_size(8.5)
        axis.yaxis.label.set_size(8.5)
        legend = axis.get_legend()
        if legend:
            for text in legend.get_texts():
                text.set_size(8)
    fig.tight_layout(pad=0.6, w_pad=2)
    _format_metric_axes(axes, ace_axes=[axes[1]])
    for axis in axes:
        axis.set_title("")
    output.parent.mkdir(parents=True, exist_ok=True)
    save_figure(fig, output, dpi=300, format="png", facecolor="white",
                bbox_inches=None if paper_data else "tight")
    plt.close(fig)




def figS1(data, output, *, paper_data=False):
    requested = (data["steps"], data["draws"])
    grid = {(r["steps"], r["samples"]): r["scores"] for r in data["points"]}
    if not grid or any(min(pair) <= 0 for pair in grid) or min(requested) <= 0:
        raise ValueError("Budget curves require positive steps and sample counts")
    # Select actual measured slices, nearest in log-budget if the main setting is off-grid.
    steps, draws = min(grid, key=lambda p: (np.linalg.norm(np.log2(p) - np.log2(requested)), p))
    reference_pair = max(grid)
    reference = grid[reference_pair]
    SCORES = (
        ("nCRPS_M", "nCRPS", "#2878b5", "o"),
        ("ES", "ES", "#cf7734", "s"),
        ("VS", "VS", "#7257a5", "^"),
    )
    details = {"figure_size_inches": [7.0, 4.05]}
    style.apply_style(8)
    plt.rcParams.update({"savefig.bbox": None, "mathtext.fontset": "stix", "axes.linewidth": 0.65})
    figure, axes = plt.subplots(2, 2, figsize=details["figure_size_inches"], sharex="col")
    for col, (x, selected_x, fixed, xlabel) in enumerate(
        (
            (sorted(s for s, m in grid if m == draws), steps, f"{draws} posterior samples", "Heun integration steps"),
            (sorted(m for s, m in grid if s == steps), draws, f"{steps} Heun steps", "Posterior samples"),
        )
    ):
        cells = [grid[n, draws] if col == 0 else grid[steps, n] for n in x]
        for key, label, color, marker in SCORES:
            y = [100 * (r[key] / reference[key] - 1) for r in cells]
            axes[0, col].plot(
                x,
                y,
                marker=marker,
                color=color,
                linewidth=1,
                markersize=3.2,
                markeredgewidth=0.65,
                label=label,
            )
        ace = [100 * (r["ACE_M"] - reference["ACE_M"]) for r in cells]
        axes[1, col].plot(
            x, ace, "D-", color="#d62728", linewidth=1.05, markersize=3.2, markeredgewidth=0.65
        )
        for row in range(2):
            axis = axes[row, col]
            axis.set_xscale("log", base=2)
            axis.set_xlim(min(x) / 1.12, max(x) * 1.12)
            axis.set_xticks(x, [str(n) for n in x])
            axis.xaxis.set_minor_locator(NullLocator())
            axis.tick_params(labelsize=7.2)
            axis.tick_params(axis="x", top=False)
            axis.axvline(selected_x, color=".38", linestyle=":", linewidth=0.8, zorder=0)
            axis.axhline(0, color=".80", linewidth=0.5, zorder=0)
            limit = 1 if row == 0 else 0.5
            axis.axhline(limit, color=".25", linestyle="--", linewidth=0.8, zorder=1)
            axis.grid(axis="y", color=".92", linewidth=0.45)
            axis.text(
                0.035,
                0.94,
                f"({chr(97 + row * 2 + col)})",
                transform=axis.transAxes,
                ha="left",
                va="top",
                fontsize=8.2,
                bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.3},
            )
        axes[0, col].text(
            0.965, 0.94, fixed, transform=axes[0, col].transAxes, ha="right", va="top", fontsize=7.2
        )
        axes[1, col].set_xlabel(xlabel, labelpad=3)
        metric_limits(axes[1, col], paper_data, (-0.39, 1.1), [-0.25, 0, 0.25, 0.5, 0.75, 1])
    axes[0, 0].set_ylabel("Relative score change (%)", labelpad=3)
    axes[0, 1].set_ylabel("Relative score change (%)", labelpad=3)
    axes[1, 0].set_ylabel("ACE change (percentage points)", labelpad=3)
    axes[1, 1].set_ylabel("ACE change (percentage points)", labelpad=3)
    metric_limits(axes[0, 0], paper_data, (-1, 21), [0, 5, 10, 15, 20])
    metric_limits(axes[0, 1], paper_data, (-0.27, 1.17), [0, 0.25, 0.5, 0.75, 1])
    selected = grid[steps, draws]
    previous_steps = [s for s, m in grid if m == draws and s < steps]
    previous_draws = [m for s, m in grid if s == steps and m < draws]

    def annotate(axis, x, y, text, position, color):
        axis.annotate(text, xy=(x, y), xytext=position, textcoords="axes fraction",
                      fontsize=6.8, color=color, arrowprops={"arrowstyle": "-", "color": color, "lw": 0.6})

    if previous_steps:
        s = max(previous_steps)
        vs = 100 * (grid[s, draws]["VS"] / reference["VS"] - 1)
        annotate(axes[0, 0], s, vs, f"VS: {vs:+.2f}%", (0.32, 0.38), "#7257a5")
    if previous_draws:
        m = max(previous_draws)
        delta = 100 * (grid[steps, m]["ACE_M"] - reference["ACE_M"])
        annotate(axes[1, 1], m, delta, f"{delta:+.2f} pp", (0.17, 0.8), "#d62728")
    max_score = max(100 * (selected[k] / reference[k] - 1) for k, *_ in SCORES)
    delta = 100 * (selected["ACE_M"] - reference["ACE_M"])
    annotate(axes[0, 0], steps, max_score, f"Max {max_score:+.2f}%", (0.49, 0.23), ".25")
    annotate(axes[1, 1], draws, delta, f"{delta:+.2f} pp", (0.52, 0.72), ".25")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.extend(
        [
            Line2D([], [], color=".25", linestyle="--", linewidth=0.8),
            Line2D([], [], color=".38", linestyle=":", linewidth=0.8),
        ]
    )
    budget_label = "Slice budget"
    if (steps, draws) == requested:
        budget_label = "Paper budget" if paper_data else "Main budget"
    labels.extend(["Paper tolerance", f"{budget_label} ({steps}, {draws})"])
    figure.text(0.52, 0.07,
                f"Reference: {reference_pair[0]} Heun steps, {reference_pair[1]} posterior samples",
                ha="center", fontsize=7)
    figure.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.008),
        ncol=5,
        fontsize=7,
        frameon=False,
        columnspacing=1.3,
        handlelength=1.9,
    )
    figure.subplots_adjust(
        left=0.092, right=0.986, bottom=0.205, top=0.975, wspace=0.28, hspace=0.18
    )
    save_figure(figure, output, dpi=600, facecolor="white")
    plt.close(figure)


def figS4(data, output, *, paper_data=False):
    domains = ordered_domains(r["domain"] for r in data)
    conditions = {}
    for r in data:
        condition, scope = r["tag"].rsplit("_", 1)
        scopes = conditions.setdefault(condition, [])
        if scope not in scopes:
            scopes.append(scope)
    names = {"iid": "Noise", "correlated": "Corr.", "heteroscedastic": "Hetero.",
             "bias": "Bias", "gain": "Gain"}
    labels = []
    for condition in conditions:
        kind, magnitude = condition.rsplit("_", 1)
        label = f"{names.get(kind, kind)} {float(magnitude):.2f}"
        if kind == "bias":
            label += r"$\sigma$"
        labels.append("Nominal" if kind == "nominal" else label)
    arms, metrics, metric_scales = (("base", "bures"), ("nCRPS_M", "ACE_M"), (1, 100))
    data = {
        (r["domain"], r["arm"], r["tag"]): {
            "nCRPS_M": r["nCRPS_percent"],
            "ACE_M": r["ACE_percent"] / 100,
        }
        for r in data
    }
    style.apply_style(8)
    plt.rcParams.update({"savefig.bbox": None, "mathtext.fontset": "stix"})
    figure, axes = plt.subplots(2, len(domains), figsize=(style.DOUBLE_COLUMN_WIDTH, 4.8), sharey="row", squeeze=False)
    colors, markers = ({"base": ".4", "bures": "#d62728"}, {"base": "o", "bures": "D"})
    for col, domain in enumerate(domains):
        for row_index, (metric, factor) in enumerate(zip(metrics, metric_scales)):
            axis = axes[row_index, col]
            for index, (condition, scopes) in enumerate(conditions.items()):
                for scope in scopes:
                    tag = f"{condition}_{scope}"
                    center = index if len(scopes) == 1 else index + (-0.19 if scope == "both" else 0.19)
                    positions = center + np.array([-0.08, 0.08])
                    values = [data[domain, arm, tag][metric] * factor for arm in arms]
                    axis.plot(positions, values, color=".65", linewidth=0.65, zorder=2)
                    for arm, xpos, value in zip(arms, positions, values):
                        axis.plot(
                            xpos,
                            value,
                            marker=markers[arm],
                            color=colors[arm],
                            linestyle="none",
                            markersize=3.0 if arm == "base" else 2.9,
                            markeredgewidth=0.7,
                            markerfacecolor=colors[arm] if scope == "both" else "white",
                            zorder=3,
                        )
            axis.set_xlim(-0.55, len(conditions) - 0.45)
            axis.set_xticks(range(len(conditions)), labels, rotation=55, ha="right", fontsize=7)
            axis.xaxis.set_minor_locator(NullLocator())
            axis.yaxis.set_minor_locator(NullLocator())
            axis.tick_params(top=False, right=False, labelsize=7)
            if row_index == 0:
                axis.tick_params(labelbottom=False)
            for condition in range(len(conditions)):
                axis.axvspan(
                    condition - 0.44,
                    condition + 0.44,
                    facecolor=".96" if condition % 2 == 0 else "white",
                    edgecolor=".72",
                    linewidth=0.6,
                    zorder=0,
                )
            axis.grid(axis="y", color=".92", linewidth=0.45)
            axis.text(
                0.03,
                0.94,
                f"({chr(97 + row_index * len(domains) + col)})",
                transform=axis.transAxes,
                fontsize=8,
                va="top",
            )
        axes[0, col].text(
            0.5,
            1.07,
            domain_label(domain),
            ha="center",
            transform=axes[0, col].transAxes,
            fontsize=8.5,
        )
    metric_limits(axes[0, 0], paper_data, (1.65, 7.65), [2, 3, 4, 5, 6, 7])
    metric_limits(axes[1, 0], paper_data, (0, 18.2), [0, 5, 10, 15])
    axes[0, 0].set_ylabel("nCRPS (%)")
    axes[1, 0].set_ylabel("ACE (%)")
    handles, legend_labels = ([], [])
    for scope, scope_name in (("both", "history + query"), ("context", "history only")):
        if not any(scope in scopes for scopes in conditions.values()):
            continue
        for arm, name in (("base", "MoRF"), ("bures", "MoRF + AST")):
            handles.append(
                Line2D(
                    [],
                    [],
                    marker=markers[arm],
                    linestyle="none",
                    color=colors[arm],
                    markersize=4,
                    markeredgewidth=0.7,
                    markerfacecolor=colors[arm] if scope == "both" else "white",
                )
            )
            legend_labels.append(f"{name}, {scope_name}")
    figure.legend(
        handles,
        legend_labels,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.012),
        ncol=2,
        frameon=False,
        fontsize=7.5,
        handletextpad=0.4,
        columnspacing=2.2,
        labelspacing=0.5,
    )
    figure.subplots_adjust(left=0.075, right=0.99, top=0.925, bottom=0.26, wspace=0.14, hspace=0.16)
    save_figure(figure, output, dpi=600, facecolor="white")
    plt.close(figure)
