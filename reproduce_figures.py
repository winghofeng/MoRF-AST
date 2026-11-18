"""Render the Case 1 manuscript and supplementary figures."""

import argparse
import json
import shutil
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

from reproduction import field_showcase, plots, recurrent

ROOT = Path(__file__).resolve().parent
FIGURES = [f"fig{n:02d}" for n in range(1, 13)] + [f"figS{n}" for n in range(1, 5)]
# Match the final manuscript's whitespace crops, in pixels at the render DPI.
CROPS = {
    "fig03": (0, 0, 4200, 1676),
    "fig04": (0, 34, 4200, 2880),
    "fig05": (0, 45, 4200, 1650),
    "fig06": (0, 23, 2100, 1430),
    "fig07": (0, 0, 4200, 1641),
    "fig08": (0, 0, 4200, 3177),
    "fig09": (0, 41, 2100, 1524),
    "fig10": (0, 38, 4200, 1707),
    "fig11": (0, 60, 4200, 2006),
    "fig12": (0, 46, 2100, 778),
    "figS1": (0, 37, 4200, 2379),
    "figS2": (0, 19, 4200, 2788),
    "figS4": (0, 84, 4200, 2810),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only", nargs="+", choices=FIGURES, help="Render selected figure IDs"
    )
    parser.add_argument("--output", type=Path, default=ROOT / "figures")
    parser.add_argument("--data", type=Path, default=ROOT / "figure_data")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    data_dir = args.data
    paper_data = data_dir.resolve() == (ROOT / "figure_data").resolve()
    curves_file = data_dir / "curves.json"
    curves = (
        json.loads(curves_file.read_text(encoding="utf-8"))
        if curves_file.exists()
        else {}
    )
    for name in args.only or FIGURES:
        output = args.output / f"{name}.png"
        # Each figure starts from the same style, independent of selection/order.
        with plt.rc_context():
            plt.rcdefaults()
            if name in ("fig01", "fig02"):
                shutil.copyfile(ROOT / "figure_data" / f"{name}.png", output)
            elif name == "fig05":
                field_showcase.render(data_dir / "field_showcase.npz", output)
            elif name == "figS3":
                recurrent.render(curves[name], output, paper_data=paper_data)
            else:
                getattr(plots, name)(curves[name], output, paper_data=paper_data)
        if name in CROPS and paper_data:
            with Image.open(output) as image:
                dpi = image.info.get("dpi", (300, 300))
                cropped = image.crop(CROPS[name])
            cropped.save(output, dpi=dpi)
        print(f"{name}: {output}", flush=True)


if __name__ == "__main__":
    main()
