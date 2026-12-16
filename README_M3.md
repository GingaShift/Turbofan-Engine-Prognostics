### Module 3 hand-off: causal multi-scale features, tuning & ensembles (C-MAPSS FD001)

Module 3 addresses the single-window plateau identified in Module 2 by engineering strictly causal multi-scale temporal features, re-evaluating candidate sensor `s14`, testing leakage-free feature selection inside cross-validation pipelines, tuning four complementary model families via engine-grouped `GridSearchCV`, and benchmarking Bagging, Voting, and Stacking ensembles (LAB 6 Part II) on the frozen engine folds (`data/folds.csv`). The full analysis, statistical tests, and figures are in `notebooks/03_features_ensembles.ipynb`.

#### What is delivered

| File                                                                   | Content                                                                                                                                                                                                                                                                                                                                                                                            |
| ---------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `notebooks/03_features_ensembles.ipynb`                              | Parts A–E: Module 2 benchmark reproduction, causal multi-scale feature engineering (`F0`–`F3`) + `s14` ablation, in-pipeline feature selection (`SelectFromModel`), engine-grouped `GridSearchCV` (`HistGBDT`, `RF`, `SVR`, `Ridge`), ensembles (`Bagging`, `Voting`, `Stacking` with engine-grouped inner CV), paired engine-level bootstrap CIs, and Module 4 hand-off |
| `README_M3.md`                                                       | Summary of Module 3 deliverables, feature engineering protocol, experimental results, and hand-off instructions for Module 4                                                                                                                                                                                                                                                                       |
| `report/figures/m3_model_comparison_and_trajectories.png`            | Multi-panel report figure comparing CV RMSE across Modules 1–3, mid-life bias (`26–75`) vs. near-failure RMSE (`RUL <= 30`), and out-of-fold engine RUL trajectories                                                                                                                                                                                                                         |
| `ai_governance/AI_AUDIT.md`, `CONTRIBUTIONS.md`, `PROMPT_LOG.md` | Module 3 sections appended (`A5`, `P4`) without altering Module 1 or Module 2 entries                                                                                                                                                                                                                                                                                                          |

#### How to run

Use the pinned group environment from `requirements.txt` (`numpy==2.4.4`, `pandas==3.0.2`, `scikit-learn==1.8.0`, `matplotlib==3.10.8`, `scipy==1.17.1`) and run `notebooks/03_features_ensembles.ipynb` from top to bottom (**Restart & Run All**) from the `notebooks/` directory (`sys.path.insert(0, "..")`).

All Module 1 & Module 2 governance rules remain strictly enforced:

1. **Test-set lock:** Never call `load_data("FD001", "test")` or `evaluate_last_cycle()` during feature selection, hyperparameter search, or ensemble weighting. `test_FD001.txt` and `RUL_FD001.txt` remain completely untouched for Module 4's single final evaluation.
2. **Frozen engine-grouped folds:** Every outer CV loop and `GridSearchCV` uses `splits = list(fold_splits(df, cfg))` from `data/folds.csv` (5 folds, 20 engines per fold). Inside `StackingRegressor`, out-of-fold meta-features are generated using explicit engine-grouped inner splits derived from `data/folds.csv` (zero `unit_id` overlap).
3. **Strict causality & pipeline encapsulation:** All rolling statistics (`mean10`, `mean30`, `delta_10_30`, `std15`) are computed per engine using current and past cycles only (`min_periods=1`, no `center=True`, verified with a `0.0` future-truncation unit test at cycle 60). All scalers and `SelectFromModel` selectors live inside `scikit-learn` `Pipeline` objects fitted strictly on training folds.

#### Multi-scale causal feature set (`F3_multiscale_14`)

Building on Module 1's per-engine baseline deviation (`baseline_k = 20`) and Module 2's forwarding of candidate sensor `s14`, each of the 14 sensors (`s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21`) is represented by 4 causal descriptors (56 features total):

* `sX_mean10`: 10-cycle trailing mean (short-term smoothed state; identical to Module 1 on the 13 core sensors, max numerical diff `3.64e-12`).
* `sX_mean30`: 30-cycle trailing mean (medium/long-horizon cumulative drift).
* `sX_delta_10_30 = sX_mean10 - sX_mean30`: local degradation velocity / acceleration between short and medium windows.
* `sX_std15`: 15-cycle trailing standard deviation (local sensor volatility near end-of-life).

#### Key findings to start from (Module 4)

All figures below are out-of-fold, engine-level CV over the 100 training engines (`rul_cap=125` unless stated otherwise):

* **Reference baselines reproduced:**
  * `M1_LinearRegression`: **18.07 ± 0.83** capped CV RMSE (`18.09` pooled, `50.54` vs. true RUL, `+16.62` bias in `26–75`).
  * `M2_RF_tuned`: **13.97 ± 1.43** capped CV RMSE (`14.04` pooled, `+5.75` bias in `26–75`).
  * `M2_HistGBDT_tuned`: **14.25 ± 1.45** capped CV RMSE (`14.32` pooled, `+4.71` bias in `26–75`). *Note: this reference uses Module 3 settings (`learning_rate=0.05`, `max_leaf_nodes=15`, `min_samples_leaf=30`, no L2), not the Module 2 tuned configuration (`learning_rate=0.03`, `max_leaf_nodes=7`, `min_samples_leaf=100`, `l2_regularization=1.0`), which scores `14.13` in `README_M2.md`. The RF and SVR references use the Module 2 settings and reproduce its scores.*
  * `M2_SVR_tuned`: **14.59 ± 1.36** capped CV RMSE (`14.65` pooled, `+3.74` bias in `26–75`).
* **Feature engineering, `s14` & feature selection ablations (`Part B`):**
  * `F1_base+s14` (14 features): **13.78 ± 1.51** capped CV RMSE (`RF_tuned`) / **14.13 ± 1.58** (`HistGBDT_tuned`).
  * `F2_multiscale_13` (52 features): **13.69 ± 1.40** capped CV RMSE (`RF_tuned`, paired Δ vs. `M2_RF_tuned`: `-0.28`, 95% CI `[-0.46, -0.09]`) / **13.57 ± 1.32** (`HistGBDT_tuned`).
  * `F3_multiscale_14` (56 features): **13.55 ± 1.48** capped CV RMSE (`RF_tuned`, paired Δ vs. `M2_RF_tuned`: `-0.40`, 95% CI `[-0.68, -0.13]`) / **13.55 ± 1.49** (`HistGBDT_tuned`, near-failure `RMSE_RUL_le_30` drops from `10.75` to `9.34`).
  * In-pipeline `SelectFromModel` (`Part B`): tree-based aggressive pruning (`RF` median importance threshold) retains only ~`5.2`–`8.2` features per fold and degrades accuracy (`SVR`: `13.52` → `15.34`; `HistGBDT`: `13.55` → `14.71`), proving that multi-scale descriptors across all 14 sensors carry complementary signal. All 56 features are retained.
* **Tuned models & Ensembles on `F3_multiscale_14` (`Parts C–D`):**
  * `M3_Ridge_Grid` (`alpha=500.0`): **17.67 ± 0.78** capped CV RMSE (`-0.40` vs. `M1_LinearRegression`, 95% CI `[-0.77, -0.01]`).
  * `M3_RF_Grid` (`max_depth=12, min_samples_leaf=15, max_features='sqrt'`): **13.55 ± 1.51** capped CV RMSE (`Bias_26_75`: `+5.62`).
  * `M3_SVR_Grid` (`C=10.0, epsilon=0.5, gamma='scale'`): **13.48 ± 0.94** capped CV RMSE (`Bias_26_75`: `+5.35`, lowest fold std across non-linear models).
  * `M3_HistGBDT_Grid` (`lr=0.03, max_iter=200, max_leaf_nodes=15, min_samples_leaf=50, l2=1.0`): **13.45 ± 1.46** capped CV RMSE (`RMSE_RUL_le_30`: `9.28`, `Bias_26_75`: `+4.91`).
  * `M3_Bagging_SVR`: **13.50 ± 0.89** capped CV RMSE (`Fit_time`: `273.32 s` with marginal `-0.02` gain over single `SVR_Grid`).
  * `M3_Voting_Uniform` / `M3_Voting_Weighted`: **13.08 ± 1.35** / **13.12 ± 1.39** capped CV RMSE (`NASA_per_row_le_90`: `4.54` / `4.57`).
  * `M3_Stacking_Ridge` (engine-grouped inner CV): **13.07 ± 1.30** capped CV RMSE (`13.13` pooled, `RMSE_RUL_le_30`: `9.28`, `Bias_26_75`: `+5.47`, `NASA_per_row_le_90`: `4.64`).
* **Best tabular/ensemble model (`M3_Stacking_Ridge`):**
  * Achieves **13.07 ± 1.30** capped CV RMSE—a statistically significant improvement of **-0.91 cycles** (`95% CI [-1.48, -0.33]`) over Module 2's best model (`M2_RF_tuned`, `13.97`) and **-4.96 cycles** (`95% CI [-5.60, -4.29]`) over the Module 1 linear baseline (`18.07`), cutting near-failure error (`RUL <= 30`) from `23.29` (M1) and `10.42` (M2) down to **`9.28` cycles**. (`M3_Voting_Uniform` is a fast runner-up at **13.08 ± 1.35**, `-0.89 [-1.39, -0.37]`, in half the fit time).
  * **Remaining limitation for Module 4:** Tabular ensembles reach **13.07** CV RMSE (just above the `< 13.0` project target) and still exhibit mid-life optimistic bias (`+3.91` cycles in `26–50`, `+7.03` in `51–75`, `+6.40` in `76–100`) because hand-crafted summary windows (`10`, `15`, `30` cycles) compress full trajectory ordering. Module 4 should train a sequence/neural architecture (e.g., 1D-CNN or LSTM following Li et al., 2018 / Zheng et al., 2017) on the exact same `data/folds.csv` splits, compare its CV RMSE and mid-life bias directly against `M3_Stacking_Ridge` (`13.07`), and finally unlock `evaluate_last_cycle()` **once** on the locked test set.
