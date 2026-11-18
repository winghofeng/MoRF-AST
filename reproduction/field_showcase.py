"""Render the benchmark spatial fields from posterior means and SDs."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.ticker import FuncFormatter, MaxNLocator

from .export import save_figure
from .style import apply_field_style


def render(data_path, output):
    methods = (("base", "MoRF"), ("ensemble", "DE"), ("mcmc", "GMR"), ("cfm_da", "MoRF + AST"))
    with np.load(data_path, allow_pickle=False) as data:
        truth = data["gt"] * 1e-3
        x, y, sensors = data["x"], data["y"], data["sensors_rc"]
        means = [data[f"{key}_mean"] * 1e-3 for key, _ in methods]
        stds = [data[f"{key}_std"] * 1e-3 for key, _ in methods]
    errors = [mean - truth for mean in means]
    field_limit = max(np.abs(field).max() for field in [truth, *means])
    error_limit = max(np.abs(error).max() for error in errors)
    sd_limit = max(sd.max() for sd in stds)
    apply_field_style()
    figure = plt.figure(figsize=(7, 3))
    grid = figure.add_gridspec(
        3, 5, left=0.045, right=0.885, top=0.99, bottom=0.12, hspace=0.35, wspace=0.12
    )
    axes = np.array([[figure.add_subplot(grid[r, c]) for c in range(5)] for r in range(3)])
    extent = [float(x[0]), float(x[-1]), float(y[0]), float(y[-1])]
    for axis in axes.flat:
        axis.set_xticks([])
        axis.set_yticks([])
    axes[0, 0].imshow(
        truth.T, origin="lower", extent=extent, cmap="RdBu_r", vmin=-field_limit, vmax=field_limit
    )
    axes[0, 0].scatter(x[sensors[:, 0]], y[sensors[:, 1]], s=1.5, c="k", marker="o", lw=0)
    axes[0, 0].set_xlabel("Ground truth\n" + r"($\bullet$ sensors)", fontsize=6.5, labelpad=2)
    for row, (fields, limit, cmap, unit) in enumerate(
        (
            (means, field_limit, "RdBu_r", "$M_{xy}$ (kN·m/m)"),
            (errors, error_limit, "RdBu_r", "Mean error (kN·m/m)"),
            (stds, sd_limit, "magma", "Posterior SD (kN·m/m)"),
        )
    ):
        for col, (field, (_, label)) in enumerate(zip(fields, methods), start=1):
            image = axes[row, col].imshow(
                field.T,
                origin="lower",
                extent=extent,
                cmap=cmap,
                norm=Normalize(0 if row == 2 else -limit, limit),
            )
            axes[row, col].set_xlabel(
                (label, "Mean error", "Posterior SD")[row], fontsize=7, labelpad=2
            )
        color_axis = axes[row, 4].inset_axes([1.05, 0, 0.05, 1])
        figure.colorbar(image, cax=color_axis)
        color_axis.set_ylabel(unit, fontsize=6.5, labelpad=3)
        color_axis.yaxis.set_major_locator(MaxNLocator(3))
        if row == 2:
            color_axis.yaxis.set_major_formatter(
                FuncFormatter(lambda value, _: f"{value:.3g}")
            )
        color_axis.tick_params(labelsize=6, pad=2)
    axes[1, 0].remove()
    axes[2, 0].remove()
    with plt.rc_context({"savefig.bbox": None}):
        save_figure(figure, output, dpi=600, facecolor="white")
    plt.close(figure)
