"""Check plotted data before exporting a figure."""

import numpy as np
from matplotlib.container import BarContainer


def data_bounds(axis):
    bounds = [[np.inf, -np.inf], [np.inf, -np.inf]]

    def add(values, dimension):
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if values.size:
            bounds[dimension][0] = min(bounds[dimension][0], float(values.min()))
            bounds[dimension][1] = max(bounds[dimension][1], float(values.max()))

    for line in axis.lines:
        in_data = line.get_transform().contains_branch_seperately(axis.transData)
        for dimension, included in enumerate(in_data):
            if included:
                add(line.get_xydata()[:, dimension], dimension)
    for collection in axis.collections:
        in_data = collection.get_transform().contains_branch_seperately(axis.transData)
        for path in collection.get_paths():
            for dimension, included in enumerate(in_data):
                if included:
                    add(path.vertices[:, dimension], dimension)
        offsets_in_data = collection.get_offset_transform().contains_branch_seperately(
            axis.transData
        )
        for dimension, included in enumerate(offsets_in_data):
            if included:
                add(collection.get_offsets()[:, dimension], dimension)
    for container in axis.containers:
        if isinstance(container, BarContainer):
            for bar in container.patches:
                add([bar.get_x(), bar.get_x() + bar.get_width()], 0)
                add([bar.get_y(), bar.get_y() + bar.get_height()], 1)
    for image in axis.images:
        extent = image.get_extent()
        add(extent[:2], 0)
        add(extent[2:], 1)
    return bounds


def save_figure(figure, output, **kwargs):
    for index, axis in enumerate(figure.axes):
        for dimension, (lower, upper) in zip(("x", "y"), data_bounds(axis)):
            if not np.isfinite([lower, upper]).all():
                continue
            limits = sorted(map(float, getattr(axis, f"get_{dimension}lim")()))
            tolerance = 1e-9 * max(1, abs(lower), abs(upper), *map(abs, limits))
            if lower < limits[0] - tolerance or upper > limits[1] + tolerance:
                raise ValueError(
                    f"Panel {index + 1} {dimension}-data [{lower:g}, {upper:g}] "
                    f"exceed limits {limits}. Expand the plotting limits before saving."
                )
        for image in axis.images:
            values = np.ma.masked_invalid(image.get_array()).compressed()
            lower, upper = image.get_clim()
            if values.size and (values.min() < lower or values.max() > upper):
                raise ValueError(
                    f"Panel {index + 1} image values exceed color limits "
                    f"[{lower:g}, {upper:g}]. Expand the color scale before saving."
                )
    figure.savefig(output, **kwargs)
