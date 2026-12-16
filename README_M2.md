# Module 2 hand-off: standard tabular models, ablations & audit (C-MAPSS FD001)

Module 2 benchmarks standard tabular models on top of Module 1's causal features and engine-level
CV protocol (`data/folds.csv`), audits metric pitfalls, and documents the exact baseline to beat in Module 3.
The full analysis and statistical tests are in `notebooks/02_baseline_models.ipynb`.

## What is delivered

| File | Content |
|---|---|
| `notebooks/02_baseline_models.ipynb` | Parts A–H: linear baseline, default & tuned tabular models (`RF_tuned`, `HistGBDT_tuned`, `SVR_tuned`), `rul_cap` & `sample_weight` ablations, `s14` candidate test, statistical audit (H1–H4), and Module 3 hand-off |
| `README_M2.md` | Summary of Module 2 results, validated benchmarks, and open leads for Module 3 |
| `AI_AUDIT.md`, `CONTRIBUTIONS.md`, `PROMPT_LOG.md` | Module 2 sections appended without altering Module 1 entries |

## How to run

Use the pinned environment from `requirements.txt` (`numpy==2.4.4`, `pandas==3.0.2`, `scikit-learn==1.8.0`, `matplotlib==3.10.8`, `scipy==1.17.1`) and run `notebooks/02_baseline_models.ipynb` from top to bottom (`Restart & Run All`) from the `notebooks/` directory (`sys.path.insert(0, "..")`).

All Module 1 rules still apply: **never** call `evaluate_last_cycle()` during model selection, always split by engine via `fold_splits(df, cfg)`, and keep any cross-engine transformation inside `make_pipeline`.

## Key findings to start from (Module 3)

All figures below are out-of-fold, engine-level CV over the 100 training engines (`rul_cap=125` unless stated otherwise):

- **Reference models to beat:**
  - `LinearRegression` baseline: **`18.07 ± 0.93`** capped CV RMSE (`50.51` vs true RUL; `+16.62` bias and `81.4%` late in `26–75`).
  - `RF_tuned` (`max_depth=10, min_samples_leaf=15, max_features='sqrt'`): **`13.97 ± 1.59`** capped CV RMSE (best overall model; beats `SVR_tuned` by `-0.62` `[-0.90, -0.33]` and the linear baseline by `-4.05` `[-4.96, -3.16]`).
  - `HistGBDT_tuned`: **`14.13`** capped CV RMSE (statistically indistinguishable from `RF_tuned`: `-0.16` `[-0.44, 0.08]`).
  - `SVR_tuned` (`C=5.0, gamma='scale', epsilon=0.5`): **`14.59 ± 1.52`** capped CV RMSE, lowest mid-life bias (`+3.74`, `56.8%` late in `26–75`).
- **`rul_cap` trade-off:** Keep **`125`** as the primary reference for comparability, and carry **`110`** as a documented alternative (improves RMSE by `-1.44` `[-1.85, -1.03]` on rows with true RUL `<= 110` and cuts `NASA/row` in `RUL <= 90` from `4.78` to `3.54`, at the cost of clipping predictions above 110).
- **`sample_weight`:** Exponential decay (`tau=40`) and `Step 2x (RUL<=60)` reduce late bias in `26–75` by **`-1.11`** `[-1.21, -1.01]` and **`-1.75`** `[-1.95, -1.55]` without degrading RMSE (`+0.09` and `+0.11`, 95% CIs include 0).
- **Candidate sensor `s14`:** Adding `s14_mean10` lowers CV RMSE from `13.97` to **`13.78`** (4/5 folds improved), but the paired 95% CI touches 0 (`-0.17` `[-0.36, 0.02]`). Re-test it with Module 3 models.
- **Test-like view (H1):** On random single cuts per engine (uniform from cycle 31), median RMSE on engines with true RUL `<= 125` drops from **`20.0`** (linear) to **`16.3`** (`RF_tuned`, cap 125) and **`15.0`** (`RF_tuned`, cap 110).
- **Main bottleneck for Module 3:** Single-window trailing means (`window=10`) plateau around `13.8–14.0` CV RMSE (above the `< 13` target) and retain `+3.74` to `+5.75` cycles of late bias in `26–75`. Focus on multi-scale temporal features (longer windows, slopes/deltas), re-testing `s14`, ensembles, and sequence/neural models.