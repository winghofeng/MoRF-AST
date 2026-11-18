"""Run Case 1 experiments."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from experiments import studies
from experiments.data import read, save
from experiments.runner import Runner

FIGURES = {
    "fig03": "domain_comparison",
    "fig04": "domain_comparison",
    "fig05": "spatial",
    "fig06": "training_amount",
    "fig07": "guidance",
    "fig08": "ablation",
    "fig09": "gate",
    "fig10": "dimension",
    "fig11": "context",
    "fig12": "sensor_count",
    "figS1": "budget",
    "figS2": "diagnostics",
    "figS3": "recurrent",
    "figS4": "mismatch",
}


def required_files(settings, figures):
    files = ["source.pt", "scoring.json", "calibration.json"]
    for domain in settings["domains"]:
        files.extend(f"targets/{domain}/{name}" for name in ("test.npz", "ctx_obs.npz"))
        if "figS2" in figures:
            files.append(f"targets/{domain}/diag_obs.npz")
    if "figS1" in figures:
        files.append("validation.npz")
    if set(figures) & {"fig09", "figS2"}:
        files.extend(f"histories/gate/check_{i:03d}.npz" for i in range(100))
    if "figS3" in figures:
        files.extend(
            f"histories/recurrent/L{d}_h{s}.npz"
            for d in settings["history_dwells"]
            for s in settings["history_seeds"]
        )
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/case1",
        help="New directory for this run (default: outputs/case1)",
    )
    parser.add_argument(
        "--settings", type=Path, default=ROOT / "experiments/settings.json"
    )
    parser.add_argument(
        "--figures", nargs="+", choices=list(FIGURES), default=list(FIGURES)
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--list", action="store_true")
    parser.add_argument(
        "--check", action="store_true", help="Check input files without training"
    )
    args = parser.parse_args()
    if args.list:
        for figure, experiment in FIGURES.items():
            print(figure, experiment)
        return
    settings = read(args.settings)
    files = required_files(settings, args.figures)
    missing = [name for name in files if not (args.data / name).is_file()]
    if missing:
        raise FileNotFoundError("Missing inputs:\n" + "\n".join(missing))
    if args.check:
        print(f"{len(files)} input files available")
        return
    if args.output.resolve().is_relative_to(args.data.resolve()):
        raise ValueError("Output directory must be outside the input directory")
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"{args.output} already exists. Choose a new --output directory.")
    save(args.output / "settings.json", settings)
    runner = Runner(args.data, args.output, settings, args.device)
    for experiment in dict.fromkeys(FIGURES[figure] for figure in args.figures):
        print(f"Running {experiment}", flush=True)
        if experiment in ("gate", "context", "diagnostics", "recurrent"):
            getattr(studies, experiment)(runner)
        else:
            getattr(runner, experiment)()
        runner.clear()


if __name__ == "__main__":
    main()
