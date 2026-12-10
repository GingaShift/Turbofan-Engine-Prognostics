# Module 4 hand-off · FD001 sequence regression

Module 4 asks whether a compact LSTM improves RUL prediction over linear regression, the M2 random forest, and the M3 stack. The network is a simplified implementation inspired by [Zheng et al., 2017, pp. 88–95](https://doi.org/10.1109/ICPHM.2017.7998311). It tests one configuration. The paper motivates learning temporal dependencies from sensor histories.

## Reproduce the environment

Validated on Windows x64 with Python 3.14.3 and CPU PyTorch 2.12.1. The dedicated environment preserves every direct pin from `requirements.txt`. From the project root in PowerShell, create it once and then activate it for work.

```powershell
$m4Env = Join-Path $env:LOCALAPPDATA 'venvs/cmapss-m4'
python -m venv $m4Env
& "$m4Env/Scripts/python.exe" -m pip install -r requirements_m4.txt
& "$m4Env/Scripts/Activate.ps1"
python -m pip check
```

PowerShell activation is optional. If local script policy prevents activation, invoke `& "$m4Env/Scripts/python.exe"` in place of `python` in the commands below. The virtual environment is outside the project archive.

## Inspect the completed results

The saved development and official runs are under `report/results/m4_development/` and `report/results/m4_official_test/`. The executed notebook already contains its outputs. To regenerate the M4 publication figures and refresh the notebook from those artifacts, use these PowerShell commands in the activated environment at the project root.

```powershell
python -m pip install -r report/requirements_m4_docs.txt
python -B -m ipykernel install --sys-prefix --name cmapss-m4 --display-name "Python (C-MAPSS M4)"
python -B -m report.m4_figures
python -B -c "from pathlib import Path; import nbformat; from nbclient import NotebookClient; p=Path('notebooks/04_deep_learning.ipynb'); n=nbformat.read(p, as_version=4); NotebookClient(n, kernel_name='cmapss-m4', timeout=120).execute(); nbformat.validate(n); nbformat.write(n,p)"
```

The ten `m4_science_*` figures are available in PNG and PDF under `report/figures/`. The figure program recomputes summary statistics from saved predictions, verifies the run manifests and their current file hashes, and leaves the saved experiments intact.

### Integrate and compile the LaTeX section

Use `report/sections/m4_deep_learning.tex` in the group article. Include the entries from `report/sections/m4_references.bib` in the group bibliography, load `amsmath`, `amsfonts`, `booktabs`, `graphicx` and `url`, and add `report/figures/` to the graphics path relative to the build directory. The supplied `report/m4_preview.tex` compiles the M4 section by itself.

```powershell
Push-Location report
tectonic m4_preview.tex  # Preview built with Tectonic 0.17.0
Pop-Location
```

With a standard TeX distribution, run `latexmk -pdf m4_preview.tex` from `report/`. The archive can use the existing preview PDF and the vector figures. Before submission, integrate the section into the group report and complete the M4 owner checks described in A6 and P5.

## Historical experiment commands

```powershell
python -B tests/test_module1.py
python -B -m unittest discover -s tests -p test_module4.py
python -B -m src.run_m4 smoke
python -B -m src.run_m4 development
```

The smoke command uses six development engines, the first 32 cycles of each, one epoch for inner validation and one epoch for refitting. It writes diagnostics to `report/results/m4_smoke/`. Its early-life targets and small sample make its scores useful only for checking the code path. Development runs all five folds and includes the relatively expensive M3 stack.

Development writes `report/results/m4_development/` with per-fold predictions, inner learning curves, pooled predictions and metrics, per-range errors, signed residuals, bootstrap intervals, and `rmse_summary.csv`. The latter reports the arithmetic mean and sample SD of the five fold RMSEs alongside the pooled row-wise RMSE. The `m4_development_*.png` figures in `report/figures/` show model comparison, learning curves, trajectories and residuals. The notebook reads saved tables and figures. A completed run writes `run.json` last. Move any existing development output directory aside to preserve it before starting a fresh run.

### Official evaluation after the development review

```powershell
python -B -m src.run_m4 final --confirm-reviewed-development
```

The completed official evaluation is already saved in this checkout. The command documents the protocol used after development review. It checks the development manifest, refits all models on the 100 training engines, and uses the **median of the five inner-selected epochs** for the LSTM. It predicts one value at each of the 100 official test endpoints. The shared evaluator checks endpoint keys, IDs 1–100, and one finite nonnegative label per engine in official file order. It reads those uncapped labels once, after predictions. The command writes `report/results/m4_official_test/` and `m4_official_test_*.png`. The existing official output directory prevents repeated evaluation in this checkout.

## Scientific protocol

- **Input and target.** M1 produces 13 causal trailing means from baseline-adjusted sensor measurements. The scaler sees the relevant training engines' original feature rows, once each, before padding. Windows have shape `(endpoints, 20, 13)`. With a four-step example, one sensor observed as `a, b, c` in cycles 1–3 produces `[a, a, b, c]` at cycle 3. Its target is the capped RUL at cycle 3. Engine, cycle, and RUL remain separate from the input tensor.
- **Model.** One forward LSTM layer of 32 units encodes the sequence. A linear head converts its last hidden state into one scalar. MSE acts on targets divided by 125, Adam uses learning rate 0.001, and predictions return to cycles. Batches contain up to 64 sequences. Runs use seed 42, two CPU threads, and PyTorch deterministic algorithms.
- **Epoch selection.** For outer fold `k`, frozen fold `(k+1) mod 5` is inner validation. The other three folds supply the 60 inner-training engines. Stop after five epochs without improvement in inner-validation MSE, at most 40 epochs. An exact tie keeps the earlier epoch. Reset weights and scaling, refit on all 80 outer-training engines for the chosen number of epochs, then predict the 20 outer-validation engines. Curve training RMSE accumulates minibatch errors during updates. Validation RMSE uses end-of-epoch weights. Clipping is applied uniformly during comparative evaluation and is excluded from the training and checkpoint losses.
- **Baselines.** Reuse M1 linear regression. M2 Part C supplies the 300-tree RF with depth 10, minimum leaf size 15, and `sqrt` candidate features. M3 notebook cell `448115c6` supplies F3 features. Cells `c32c9bf4` and `237954ed` supply the four base estimators and the positive Ridge meta-model. Each base estimator keeps its own scaler. Stacking builds meta-features with four grouped folds during development and five on the full training set. Focused tests compare the feature port with the historical function and check inner partitions.
- **Interpretation.** Use mean capped-RUL fold RMSE as the primary development metric and uncapped last-observation RMSE as the primary official metric. MAE reports typical absolute error. Positive signed error indicates late predictions and the NASA score penalizes those more strongly for equal magnitude. Compare its total only on identical endpoints. Whole-engine percentile bootstrap intervals use 2,000 draws and the same sampled engines for paired LSTM-minus-baseline differences. These intervals describe evaluation uncertainty conditional on fitted models.
- **Limitations.** The previous modules selected preprocessing or model settings on their reported folds, including the M3 stack's base-model settings. Replaying a frozen configuration preserves the benchmark and its selection optimism. The LSTM uses separate inner validation for epoch selection. Cycle-level scores weight engines with longer traces more heavily. Large errors far from failure can dominate the NASA score. Discuss the cap's effect at high true RUL, late bias near failure, train/validation separation, and generalization beyond simulated FD001 when the full results are available.

## Oral-defense map

| Code | What to explain |
|---|---|
| `sequence.inner_split` | Why engine IDs stay disjoint and when each fold is used |
| `sequence.fit_scaler`, `build_sequences` | Fit before padding, build causal windows, retain the endpoint key |
| `deep_learning.LSTMRegressor.forward` | The last hidden state summarizes the history for scalar regression |
| `deep_learning.train_lstm`, `predict` | Adam and MSE, best epoch, fresh refit, conversion back to cycles |
| `run_m4.lstm_fold`, `run_development`, `run_final` | Inner epoch selection, outer scoring, final refit, and separation of the two experiments |
| `m4_baselines.baseline_models`, `evaluation.align_predictions` | Grouped stacking and one-to-one pairing on engine and cycle |
| `m4_results.score_predictions`, `bootstrap_intervals` | What each metric measures and why the resampling unit is an engine |
