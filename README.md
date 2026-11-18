<h1 align="center">MoRF-AST</h1>

<p align="center">Modal Residual Flow Matching with Context-Conditioned Affine Spread Transport</p>

<p align="center">
  <a href="https://doi.org/10.1016/j.cacaie.2026.100269">Paper</a> ·
  <a href="#install">Install</a> ·
  <a href="#run-experiments">Experiments</a>
</p>

Case 1 reconstructs full-field bridge responses from sparse sensor observations.

![MoRF-AST methodology overview showing source-domain training and full-field reconstruction at deployment](figure_data/fig01.png)

## Install

The local release includes one code ZIP and five Case 1 input ZIPs. Keep all
six ZIPs together in one folder. From that folder, use Python 3.11 or later
to extract the code into a new `MoRF-AST` directory. Run the remaining
commands from inside that directory.

```sh
python -m zipfile -e morf_case1_public_candidate_20261118.zip MoRF-AST
cd MoRF-AST
```

Install the experiment and plotting dependencies in your Python environment.

```sh
python -m pip install ".[plot]"
```

For experiments alone, run `python -m pip install .`. For GPU experiments,
use a PyTorch build that supports your GPU. The figures use Times New Roman.

## Plot

```sh
python -u reproduce_figures.py
python -u reproduce_figures.py --only fig03 fig05 figS3
```

Outputs go to `figures/`. Figures 1–12 and S1–S4 are included.
Figures 1–2 are supplied artwork. `figure_data/` contains the numerical results used in the paper.

## Run experiments

Extract all five input ZIPs from the parent folder into the same `data/`
directory. These local attachments contain the complete Case 1 inputs and
can be unpacked offline.

```sh
python -m zipfile -e ../case1-base.zip data
python -m zipfile -e ../case1-targets-1.zip data
python -m zipfile -e ../case1-targets-2.zip data
python -m zipfile -e ../case1-targets-3.zip data
python -m zipfile -e ../case1-targets-4.zip data
python -u run_experiments.py --data data --check
```

With the supplied `experiments/settings.json`, the check reports
`170 input files available`. To run and plot Figures 3–4, use the same
`data/` directory.

```sh
python -u run_experiments.py --data data --figures fig03 fig04 --output outputs/case1
python -u reproduce_figures.py --data outputs/case1/figure_data --only fig03 fig04 --output outputs/case1/figures
```

Figures selected together share trained models. Omit `--figures` to run all
listed experiments. Each run creates a new `--output` directory for its settings,
models and results. To try different parameters, save a copy of
`experiments/settings.json` as `my_settings.json`, edit it and choose a new output directory.

```sh
python -u run_experiments.py --settings my_settings.json --figures fig03 fig04 --output outputs/trial-02
```

| Figures | Experiment |
| --- | --- |
| 3–4 | Domain comparison and signed coverage error |
| 5 | Spatial reconstruction for O-HD event 795, selected by raw response peak |
| 6–8 | Training amount, guidance, mean/spread ablations |
| 9–12 | Gate, POD dimension, context size, sensor count |
| S1–S4 | Sampling budget, observable moments, recurrent histories, sensor errors |

Input layout:

```text
data/
  source.pt
  validation.npz
  scoring.json
  calibration.json
  targets/<domain>/{test,ctx_obs,diag_obs}.npz
  histories/gate/check_000.npz ... check_099.npz
  histories/recurrent/L<dwell>_h<seed>.npz
```

`source.pt` contains `mu`, `V`, `sig2`, `energy`, `field_scales`, `sensor_scales`,
`training_coefficients`, `validation_coefficients`, `training_observations`
and `validation_observations`, plus training/validation run IDs.
`subsets[N]` supplies the separately fitted representation and encoded data for Figure 6.
Field NPZs contain `fields_full`. Target, context and gate NPZs include `seed_run`,
with `sensor_values` in observation files.

## Tools

`src/morf` provides the model and AST. `bridge_sim`, `bridge_data`, `baselines`
and `metrics` provide simulation, data handling, comparisons and scores.

Code: MIT. Figure data and artwork: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
