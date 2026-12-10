# Module 1 hand-off: data, features, validation protocol (C-MAPSS FD001)

Module 1 delivers everything needed to train models on FD001 without redoing the
preprocessing and without data leakage. The analysis behind every decision is in
`notebooks/01_eda_preprocessing.ipynb`.

## What is delivered

| File | Content |
|---|---|
| `config.json` | All decisions: 13 selected sensors, dropped columns, `window=10`, `baseline_k=20`, `rul_cap=125`, CV scheme, seed 42, relative paths, names of the 13 feature columns |
| `src/preprocessing.py` | `load_data`, `add_rul`, `build_features`, `make_pipeline`, `fold_splits` (+ `load_config`, `load_folds`) |
| `src/evaluation.py` | `rmse`, `nasa_score`, `error_by_rul_range`, `evaluate_last_cycle` (final test evaluation) |
| `data/folds.csv` | `unit_id`, `fold` (0-4): the engine-level folds, generated once. 20 engines per fold |
| `tests/test_module1.py` | Sanity tests of all the above (`python tests/test_module1.py`) |
| `data/raw/CMAPSSData/` | Raw NASA files, unchanged. No pre-scaled or pre-processed data is shipped |

## How to run

Install the pinned versions shared by the whole group (`requirements.txt`: `numpy==2.4.4`, `pandas==3.0.2`, `scikit-learn==1.8.0`, `matplotlib==3.10.8`, `scipy==1.17.1`), with the `python` of your own environment
(e.g. Anaconda's `python.exe` if `python` is not on your PATH):

```
python -m pip install -r requirements.txt
```

All 11 tests of `tests/test_module1.py` pass with these versions, and the notebook outputs were produced with them.
`data/folds.csv` was generated once with scikit-learn 1.9.1; it is read from disk, never recomputed (see rule 2).

Run from the project root (from `notebooks/`, first do `import sys; sys.path.insert(0, "..")`).

### Usage example

```python
import numpy as np
from sklearn.linear_model import LinearRegression
from src.preprocessing import load_config, load_data, add_rul, build_features, make_pipeline, fold_splits
from src.evaluation import rmse, error_by_rul_range

cfg = load_config()
df = build_features(add_rul(load_data("FD001", "train"), cap=cfg["rul_cap"]), cfg)   # causal, per engine
X, y = df[cfg["feature_columns"]], df["RUL_capped"]
pred = np.empty(len(df))
for train_idx, val_idx in fold_splits(df, cfg):                                      # engines from data/folds.csv
    pipe = make_pipeline(LinearRegression(), cfg).fit(X.iloc[train_idx], y.iloc[train_idx])
    pred[val_idx] = pipe.predict(X.iloc[val_idx])                                    # scaler fitted on train folds only
print(f"RMSE vs RUL_capped: {rmse(y, pred):.2f} | RMSE vs true RUL: {rmse(df['RUL'], pred):.2f}")
print(error_by_rul_range(df["RUL"], pred).round(2))
```

Expected output: `RMSE vs RUL_capped: 18.09 | RMSE vs true RUL: 50.54`, then the table by RUL range.

What the features are: for each of the 13 sensors, `sX_mean10` is the trailing 10-cycle mean of
(sensor value minus the mean of that engine's first 20 cycles). Before cycle 20, and for an engine
shorter than 20 cycles, the baseline is the mean of the cycles seen so far. Nothing uses future cycles
or other engines.

## THE RULES for other modules

1. **Never use the test or RUL files**, except through `evaluate_last_cycle()`, once, at the very end,
   with a pipeline refitted on all 100 training engines. Never for model selection.
   `load_data(split="test")` is locked and raises an error anywhere else.
2. **Always split by engine using `data/folds.csv`** (`fold_splits`). Do not regenerate the folds:
   `GroupKFold` gives different folds depending on the scikit-learn version.
3. **Anything that learns statistics across engines goes inside `make_pipeline`**, so it is fitted in the
   CV training folds only (scaler, PCA, feature selection, imputation, sample weights from training targets).
4. **Always report the error against the TRUE RUL and by RUL range** (`error_by_rul_range`), not only
   against the capped RUL. Report the NASA score next to RMSE.

## Key findings to start from

All figures are out-of-fold, engine-level CV on the 100 training engines, from the notebook (Parts D, H) run with the
pinned versions. Unless stated otherwise, RMSE is the mean of the 5 fold RMSEs against the capped target.

- **Baselines to beat** (final features, capped target, all rows): linear regression **18.07** (fold std 0.93);
  default `HistGradientBoostingRegressor` **14.72** (fold std 1.76) (H4a). Near failure (true RUL <= 30): 23.29 and 10.86.
  The linear model underfits; default boosting overfits (train 8.02 vs validation 14.72).
  The usage example above gives 18.09 for the linear model because it pools all rows instead of averaging the folds.
- **Row-level vs engine-level split (H1).** Linear regression: 21.54 vs 21.68, no visible leak.
  On smoothed features, gradient boosting: 14.97 vs 19.66; k-nearest neighbours: 8.26 vs 22.35.
  A row split is optimistic for flexible models and ranks them in the wrong order.
- **Quick models are late (optimistic) in the 26-75 RUL range** (D1b, raw sensors): mean error +11.9 to +20.5 cycles.
  With the final features, Module 2 measures +16.62 for the linear baseline (`README_M2.md`).
- **Sample weighting is a trade-off, not a free gain** (D1b, raw sensors). Inverse-frequency weights lower the
  critical-region error of the linear model and cut the NASA score per row of boosting by 38%, but make the healthy range
  (RUL >= 125) and the overall RMSE worse. Module 2 tests other weightings with confidence intervals (`README_M2.md`).
- **The per-engine baseline is the step that matters** (boosting 18.72 to 14.72, linear 21.68 to 18.07, H4a).
  Smoothing alone does not help.
- **Open points for Module 2:** the cap as a hyperparameter, scored against the true RUL (C2; Module 2 carries 110 as an
  alternative to 125); `s14` (dropped, redundant with `s9`) could be re-tested; a capped model cannot predict above 125,
  so test engines cut far from failure will be scored badly whatever the model.
