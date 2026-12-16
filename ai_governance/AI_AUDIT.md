# AI_AUDIT.md – "Catch & Correct" report

Substantive flaws found in AI-generated analysis or code, with root cause, fix and verification.
Requirement: at least 4 entries in total, at least 1 per student.

| ID | Owner | Module | Flaw | Severity | Status |
|---|---|---|---|---|---|
| A1 | Sébastien | M1 | False claim that cross-validation folds are identical across scikit-learn versions | High (reproducibility) | Fixed |
| A2 | Sébastien | M1 | Per-engine baseline left OFF by default although it is the most useful preprocessing step | Medium (performance, inconsistent documentation) | Fixed |
| A3 | Sébastien | M1 | Feature (s9) justified on a feature set later replaced | Medium (unsupported justification) | Fixed, conclusion holds |
| A4.1 | Jeongbin PAE | M2 | Caps compared on capped RMSE; sample weights built before the CV loop | Medium (invalid comparison, latent leak) | Fixed |
| A4.2 | Jeongbin PAE | M2 | "Last-Cycle RMSE" is the error at failure (true RUL = 0), not a test-like cut | High (mislabelled metric quoted as evidence) | Fixed |
| A4.3 | Jeongbin PAE | M2 | `NASA / row` over all rows used as a cap-invariant metric | High (wrong conclusion on the cap) | Fixed |
| A4.4 | Jeongbin PAE | M2 | Rankings and effects stated without uncertainty | Medium (overclaim) | Fixed |
| A5.1 | Anna GOMES | M3 | Unverified return-schema assumption in `build_multiscale_features` (`KeyError` on raw sensors) | Medium (runtime/pipeline contract) | Fixed |
| A5.2 | Anna GOMES | M3 | Inner-fold row leakage in `StackingRegressor` (`cv=5` default) & `GridSearchCV` selection optimism | High (data leakage, overclaim) | Fixed |
| A6 | Eden ELFASSY | M4 | Read-only NumPy targets passed through the PyTorch tensor conversion interface | Medium (tensor input contract) | Fixed. Independently verified by Eden. Regression rerun by Codex. |
| A7 | Eden ELFASSY | M4 | Operational interpretation of the global development NASA score | Scientific interpretation | Refined. Recomputed by Codex and independently verified by Eden. |

---

## A1 – Fold stability across library versions (Sébastien, M1)

**What the AI produced.** The Part C self-check of an earlier version of `01_eda_preprocessing.ipynb` (the per-part self-checks were later removed; only the final self-check remains) stated that `GroupKFold` (no shuffling) produces the same engine-to-fold assignment on any scikit-learn version, so the per-fold results were reproducible.

**Why it is wrong.** Tested during the hand-off pre-checks: between scikit-learn 1.5.2 and 1.9.1, **30 of the 100 engines land in a different fold**. Per-fold numbers (and any comparison between modules) would silently change with the installed version.

**Root cause.** An assumption about library behaviour stated as fact, without being tested on more than one version.

**Fix.**
- Folds generated **once** and frozen in `data/folds.csv` (unit_id → fold 0–4).
- Every cross-validation in the notebook and in `src/` now reads this file (`engine_folds` / `fold_splits`); no cell calls `GroupKFold` to split any more.
- The false sentence is corrected in the notebook, and a new cell in Part H1 compares the file with the installed `GroupKFold` output.

**Verification.** On scikit-learn 1.9.1: 0 of 100 engines differ from the file; notebook re-run end to end, 0 cells with changed numbers. On scikit-learn 1.5.2: linear and k-NN results identical. Gradient boosting still moves slightly (H4a RMSE 14.72 vs 14.59) because its implementation changed between versions, so **one scikit-learn version must be pinned for the whole group** in `requirements.txt`.

*Version note.* The checks above were run before the versions were pinned. In the delivered notebook (scikit-learn 1.8.0, pinned), the cell in Part H1 shows that the installed `GroupKFold` differs from `data/folds.csv` for 30 of the 100 engines, which is why every result reads the file.

---

## A2 – Per-engine baseline disabled by default (Sébastien, M1)

**What the AI produced.** In Part G, the AI implemented the per-engine baseline subtraction (`baseline_k`) as an *optional* step, **off by default**, and documented it as such in the G1 table. It assumed that smoothing alone (trailing mean) was the useful step.

**Why it is wrong.** The H4a experiment (5 engine-level folds, capped target) showed the opposite for gradient boosting:

| Features | Validation RMSE (HGB), scikit-learn 1.9.1 (when caught) | Same, scikit-learn 1.8.0 (pinned, delivered notebook H4a) |
|---|---|---|
| trailing mean, window 10, no baseline | 19.74 | 19.66 |
| trailing mean, window 10, baseline_k = 20 | **14.59** | **14.72** |

Smoothing **without** baseline was even worse than raw values (18.74; 18.72 with the pinned version), and the final configuration uses `baseline_k = 20`, so the G1 table contradicted the delivered pipeline.

**Root cause.** A preprocessing default chosen from intuition before the evaluation existed, then not updated when Part H produced evidence.

**Fix.** Baseline step ON by default (`baseline_k = 20`) in the feature class, the pipeline and `config.json`; G1 table rewritten with the H4a numbers; cells that deliberately use no baseline now say so.

**Verification.** Notebook re-run end to end with unchanged numbers; `config.json` and the notebook produce identical features (difference 0.0, test `test_features_match_notebook`).

---

## A3 – Keeping s9 justified on an outdated feature set (Sébastien, M1)

**What the AI produced.** In Part F1, the decision "keep s9, drop s14" was supported by an ablation on **raw single-cycle** sensor values. Part H later replaced those inputs with baseline-deviation, 10-cycle-smoothed features, but the justification was not re-tested. This matters because s9 is ambiguous: it rises in some engines and falls in others (negative correlation with RUL in only 71% of engines).

**How it was caught.** The hand-off prompt (PROMPT_LOG P2) required the owner's pre-check: "state how s9 enters the features and justify keeping it".

**Fix and verification.** Ablation re-run on the **final** features, same 5 engine folds:

| Model | With s9 | Without s9 | Folds worse without s9 |
|---|---|---|---|
| Linear regression | 18.07 | 18.17 | 4 of 5 |
| Gradient boosting, scikit-learn 1.9.1 (when caught) | 14.59 | 15.61 | 5 of 5 |
| Gradient boosting, scikit-learn 1.8.0 (pinned, re-run) | 14.72 | 15.54 | 5 of 5 |

The linear results are the same with both versions.

The conclusion holds: s9 is kept, as a single feature `s9_mean10` (smoothed deviation from the engine's baseline, never a raw level). The gain is clear for the tree model and negligible for the linear model, which cannot use a signal whose direction depends on the engine.

---

## Additional checks by the module owner (no flaw found, kept for traceability)

- **Causal window:** trailing `rolling(10, min_periods=1)` per engine, no `center=True`; truncating an engine's future leaves its features unchanged (difference 0.0).
- **Test-set isolation:** `load_data(split="test")` is refused outside `evaluate_last_cycle`; during all tests the only raw file opened is `train_FD001.txt`.
- **Unverified claim refused:** asked to write that test trajectories were checked to start at cycle 1, the AI refused because it had not opened the test file, and documented the verified status instead (train: 100/100 engines start at cycle 1; test: checked automatically by `build_features` at final evaluation).

---

## A4.1 – Cap compared on capped RMSE; sample weights built outside the CV loop (Jeongbin PAE, M2)

**What the AI (Gemini) produced.** The first draft compared models trained with different target ceilings (`rul_cap` in {90, 100, 110, 115, 125}) directly on `Val RMSE (cap)`, and computed the `sample_weight` arrays once over all rows, before the cross-validation loop.

**Why it is wrong.**
1. The target changes with the cap. `Val RMSE (cap)` falls from `13.97` (cap 125) to `9.34` (cap 90) only because the target variance shrinks, while the error near failure barely moves (`RMSE (RUL <= 30)`: `10.42` vs `10.36`). A lower cap looks better for the wrong reason.
2. Building weights outside the loop is safe only for weights that are a function of each row's own RUL, which is the case for the two weight functions used here (the training weights are identical either way, so no number changed). It leaks for any weight that uses population statistics, for example inverse-frequency weights computed from the target histogram, because the validation targets then shape the training weights.

**How it was caught.** During a review of the first version of the cap comparison (D1), then confirmed by the module owner by comparing the capped and true-RUL errors across caps.

**Root cause.** A metric chosen without checking that it is comparable across targets, and a habit that is safe only for row-wise weight functions.

**Fix.** The caps are compared against the **true** RUL on the same rows (`RMSE (RUL <= 110)`, bias in `26-75`), and `weight_fn(y_target[train_idx], rul_true[train_idx])` is evaluated inside each training fold of `evaluate_cv()`, so the property holds by construction.

**Verification.** Part D reproduces the `13.97` vs `9.34` gap. Part H3 compares caps against the true RUL on rows with true RUL <= 110: cap 110 vs cap 125 gives `-1.44` (95% CI `[-1.85, -1.03]`).

---

## A4.2 – "Last-Cycle RMSE" is the error at failure (Jeongbin PAE, M2)

**What the AI (Gemini) produced.** `evaluate_cv` computed a "test-like last-cycle RMSE": one prediction at the last row of each validation engine. It was quoted in Parts B-G as evidence of test behaviour (`9.46` for the tuned random forest, `31.60` for the linear baseline).

**Why it is wrong.** Training engines run to failure, so the last row of each engine has a true RUL of 0 (Part H1 shows that the only true RUL found at that row, for the 20 validation engines of fold 0, is 0). The metric is the error exactly at failure. It says nothing about the test engines, whose last observed cycle is a truncation point before failure.

**How it was caught.** During an audit pass with Claude (see PROMPT_LOG P3), then reproduced by the module owner in Part H1.

**Root cause.** A definition taken from the test protocol ("last observed cycle") was transferred to training engines, where "last" means "failure".

**Fix.** The column is renamed `RMSE at failure (RUL=0)` and is no longer quoted as a test estimate. A test-like protocol is added in Part H1: one random cut per engine, 1,000 draws, scored against the true RUL, with the cut distribution stated as an assumption (uniform from cycle 31). On engines whose true RUL is <= 125, the median RMSE is `20.0` for the linear baseline and `16.3` for the tuned random forest (95% interval of the draws `[14.2, 18.6]`).

**Verification.** Part H1.

---

## A4.3 – `NASA / row` over all rows used as a cap-invariant metric (Jeongbin PAE, M2)

**What the AI (Gemini) produced.** D1 and Part G listed `NASA / row` among the "cap-invariant metrics" and concluded that cap 125 "avoids severe early-life penalties" (`76,070` at cap 125 vs `480,182` at cap 100 and `1,027,871` at cap 90).

**Why it is wrong.** The metric is averaged over all rows, including rows with true RUL up to 361 that a capped model can never reach. For those rows the model is early by construction and the penalty `exp(-d/13)` explodes: about 100% of the total NASA score comes from rows with true RUL > 125. The metric therefore depends strongly on the cap, and its order reverses on the rows that every cap can reach (true RUL <= 90): `2.40` at cap 90 vs `4.78` at cap 125.

**How it was caught.** During an audit pass with Claude (see PROMPT_LOG P3), then reproduced by the module owner in Part H2.

**Root cause.** A metric used outside its meaningful region, with no check of where the score comes from.

**Fix.** `NASA / row` over all rows is no longer used to choose the cap. Part H2 reports it over all rows and over true RUL <= 90, with the share of the total coming from far rows. The cap is presented as a trade-off (accuracy near failure vs ability to predict far from failure) that depends on the unknown distribution of the test cut points; the group keeps 125 as the reference and 110 as a documented alternative.

**Verification.** Part H2 table.

---

## A4.4 – Rankings and effects stated without uncertainty (Jeongbin PAE, M2)

**What the AI (Gemini) produced.** Part G ranked the tuned models ("`RF_tuned` achieves the lowest overall CV RMSE") and stated that adding `s14` "improves `RF_tuned` across all accuracy metrics" (`13.97` to `13.78`), with no interval.

**Why it is wrong.** The differences are much smaller than the fold standard deviation (about 1.5). A paired bootstrap over engines (Part H3) shows: random forest vs boosting `-0.16` (95% CI `[-0.44, +0.08]`, not distinguishable); `s14` `-0.17` (`[-0.36, +0.02]`, better in 4 of 5 folds, weak evidence). Only random forest vs SVR (`-0.62`, `[-0.90, -0.33]`) and any model vs the linear baseline (`-4.05`, `[-4.96, -3.16]`) are clear. The effect of the sample weights on the late bias is real (`-1.11` and `-1.75` cycles, intervals far from 0) with no change in RMSE, so that claim stands.

**How it was caught.** During an audit pass with Claude (see PROMPT_LOG P3), then reproduced by the module owner in Part H3.

**Root cause.** Point estimates compared as if they were exact, with rows of the same engine treated as independent when judging noise.

**Fix.** Part G is rewritten with intervals, the resampling unit is the engine, and the optimism of tuning on the same 5 folds is stated as a limitation (H4).

**Verification.** Part H3 table.

---

## Additional checks by the Module 2 owner (no flaw found, kept for traceability)

- **Test-set isolation:** only `load_data("FD001", "train")` is called in the notebook.
- **Reproduction:** `RF_tuned` `13.97` (mean of fold RMSE) reproduced in an independent environment.
- **Early stopping of boosting:** `HistGradientBoostingRegressor` switches early stopping on by itself above 10,000 rows, with a random row-level validation split. Here it never triggers: all 5 folds reach `max_iter = 150`, and the pooled RMSE is `14.21` with or without it. Set `early_stopping=False` in Module 3 so that `max_iter` is tuned with the engine folds.
- **`s14` construction:** the manual `s14_mean10` of Part E equals `build_features` run with 14 sensors (maximum absolute difference `4e-12`).
- **Weights:** computed from training-fold rows inside each fold.

---

## A5 –  (Anna GOMES, M3)

---

#### A5.1 – Unverified return-schema assumption in `build_multiscale_features` (Anna GOMES, M3)
**What the AI produced.** In the first draft of Part B (`build_multiscale_features`), the AI called `df_out = build_features(df_with_rul, cfg)` and then ran `df_out.groupby("unit_id")[s].apply(...)` on raw sensor names (`s2`, `s3`, ..., `s14`) to compute longer trailing means (`mean30`), degradation deltas (`delta_10_30`), and rolling standard deviations (`std15`).
**Why it is wrong.** Module 1's `build_features()` drops the raw sensor columns (`s1..s21`) and returns only `unit_id`, `cycle`, `RUL`, `RUL_capped`, and the 13 `sX_mean10` columns. Running the cell raised `KeyError: 'Column not found: s2'`.
**How it was caught.** Immediate runtime failure when executing Part B Cell 1 of `notebooks/03_features_ensembles.ipynb`.
**Root cause.** The AI assumed `build_features()` appended engineered columns onto the raw DataFrame rather than inspecting its return schema in `src/preprocessing.py`.
**Fix.** Updated `build_multiscale_features()` to compute the per-engine causal baseline deviation directly from the input DataFrame `df_with_rul[s]` (which retains all raw sensor columns), while still asserting numerical equivalence (`max_diff < 1e-10`; actual max diff `3.64e-12` due to IEEE-754 floating-point addition order) against `build_features()` on the 13 baseline `sX_mean10` columns.
**Verification.** Notebook Part B runs cleanly; both the Module 1 equivalence assertion (`3.64e-12 < 1e-10`) and the future-truncation causality unit test (`max_causal_diff == 0.0` at cycle 60) pass.

---

#### A5.2 – Inner-fold row leakage in `StackingRegressor` and CV selection optimism in `GridSearchCV` (Anna GOMES, M3)
**What the AI produced.** Standard `scikit-learn` stacking templates (`StackingRegressor(estimators=..., final_estimator=Ridge())`) default to `cv=5` (an ungrouped row-level `KFold` inside each outer training fold), and `GridSearchCV` selects hyperparameters by maximizing CV score directly on the frozen 5 folds (`data/folds.csv`) without flagging selection optimism.
**Why it is wrong.**
1. With `cv=5` (default), `StackingRegressor` generates out-of-fold meta-features by splitting rows of the same engine across inner train and inner validation folds. Because consecutive cycles of an engine share baseline characteristics and smooth trajectories (Module 1 H1 showed 98.4% nearest-neighbor engine overlap under row splits), flexible base learners (`HistGBDT`, `RF`, `SVR`) overfit the inner folds and distort the meta-learner weights.
2. Reporting `GridSearchCV.best_score_` directly as an unbiased generalization estimate ignores the selection bias of searching multiple hyperparameter grids on the exact same 5 engine folds.
**How it was caught.** Audited against Module 1 Rule 2 ("never split train/validation by rows; all splits must be by `unit_id`") and Module 2 H4 ("optimism of tuning on the same 5 folds") before finalizing Part D.
**Root cause.** Relying on `scikit-learn`'s default `cv=5` parameter inside meta-estimators (`StackingRegressor`) where row-level splitting silently re-enters even when the outer loop is engine-grouped.
**Fix.**
- Inside each outer fold `(tr_idx, va_idx)`, built an explicit engine-grouped `inner_cv` list from `data/folds.csv` (partitioning the 80 training engines into 4 disjoint 20-engine folds) and passed `cv=inner_cv` to `StackingRegressor`.
- Kept all model comparisons strictly paired on the frozen outer folds with 2,000-resample engine-level paired bootstrap 95% confidence intervals, and explicitly documented `GridSearchCV` selection optimism in `README_M3.md` (deferring final unbiased confirmation to `evaluate_last_cycle()` on the locked test set in Module 4).
**Verification.** Verified in Part D that every `inner_cv` split has zero `unit_id` overlap between inner train and inner validation sets; `M3_Stacking_Ridge` achieves `13.07 ± 1.30` capped CV RMSE (`-0.91 [-1.48, -0.33]` vs. `M2_RF_tuned`) strictly out-of-fold on the 5 frozen engine splits.

---

#### Additional checks by the Module 3 owner (no flaw found, kept for traceability)
* **Test-set isolation:** Only `load_data("FD001", "train")` is called in `notebooks/03_features_ensembles.ipynb`; `test_FD001.txt` and `RUL_FD001.txt` remain completely untouched.
* **HistGBDT early stopping disabled:** Followed Module 2's audit recommendation (`early_stopping=False`) so `max_iter` (`200`) is tuned cleanly on engine-grouped splits rather than an internal random row split.
* **In-pipeline feature selection (`SelectFromModel`):** Evaluated strictly inside `Pipeline` on training folds; aggressive tree-based pruning (`5.2–8.2` features retained) worsened `SVR` (`13.52` → `15.34`) and `HistGBDT` (`13.55` → `14.71`), so all 56 multi-scale features were retained.


---

## A6 – Read-only NumPy targets in PyTorch conversion (Eden ELFASSY, M4)

**What the AI produced.** Codex initially converted the capped-RUL target array in `src/deep_learning.py` as follows.

```python
torch.as_tensor(np.asarray(targets), dtype=torch.float32) / denominator
```

**How it was caught.** The first FD001 development smoke run hit the NumPy-to-PyTorch conversion with a read-only target array from pandas. PyTorch warned that writing to a tensor created from that array would have undefined behaviour. The smoke run completed and its predictions were finite.

**Root cause.** `np.asarray` can reuse the existing NumPy array, preserving its read-only flag. PyTorch can wrap a compatible CPU array without copying, so a tensor and the array can refer to the same storage. A dtype conversion can require a copy, but specifying `dtype=torch.float32` does not guarantee that the NumPy buffer is writable when PyTorch first receives it. An in-place operation on a tensor still backed by read-only storage would violate that storage contract. The original scaling division was out of place. The evidence establishes a conversion warning and an unsafe input contract. Numerical corruption or reduced accuracy was not established. [PyTorch tensor conversion](https://docs.pytorch.org/docs/stable/generated/torch.as_tensor.html) · [PyTorch NumPy storage sharing](https://docs.pytorch.org/docs/stable/generated/torch.from_numpy.html)

**Fix.** Allocate a writable NumPy copy with the required dtype before conversion. `torch.from_numpy` shares that new buffer, isolating the source targets. The division still applies the existing target normalization and produces the same target values.

```python
target_values = np.array(targets, dtype=np.float32, copy=True)
target_tensor = torch.from_numpy(target_values) / denominator
```

**Regression verification by Codex.** `TrainingTests.test_readonly_pandas_targets_do_not_create_readonly_tensors` deliberately supplies read-only targets `[50, 49]`, treats `UserWarning` as a failure, fits for one epoch on two synthetic windows, and checks that the original values are intact. During implementation this test reproduced the warning before the fix and passed afterward. The development smoke rerun also passed with user warnings treated as errors. On 10 December 2026 Codex reran the following test in `cmapss-m4`. It passed, with one test run in 3.549 seconds.

```powershell
python -B -m unittest tests.test_module4.TrainingTests.test_readonly_pandas_targets_do_not_create_readonly_tensors -v
```

**Personal verification by Eden.** On 10 December 2026 I ran the independent conversion snippet in `cmapss-m4`. It reproduced the warning from the original conversion and verified the corrected values without fitting a model. My terminal output was as follows.

```text
TEST 1 - Original AI-generated code
The given NumPy array is not writable, and PyTorch does not support non-writable tensors. This means writing to this tensor will result in undefined behavior.
Original problem reproduced successfully.

TEST 2 - Corrected code
Corrected values: [50.0, 49.0]
Correction verified successfully.

A6 VERIFICATION PASSED
```

---

## A7 – Interpreting the global development NASA score (Eden ELFASSY, M4)

**What the AI stated.** After examining the first development results, ChatGPT wrote the following in the *Machine Learning A4* project conversation on 10 December 2026. Quotations are preserved in the original French.

> Et même s'il ne dépasse pas tous les modèles de tes camarades, il présente un avantage particulièrement intéressant dans le contexte de la maintenance aéronautique.

> Notre LSTM obtient le meilleur NASA Score parmi les quatre modèles.

The second statement correctly described the global development ranking. The assistant also acknowledged that large early-life errors could dominate the score and that the evidence did not establish greater safety. The reference to a potential maintenance advantage warranted checking which life stages drove the ranking.

**Why the interpretation needed refinement.** For signed error `e = predicted RUL - true RUL`, the NASA score sums `exp(e/10) - 1` for late predictions and `exp(-e/13) - 1` for early predictions. The total therefore depends on the number, sign and magnitude of errors. Training toward a target capped at 125 cycles can create large negative errors when evaluated against uncapped early-life RUL. The exponential penalty can make these endpoints dominate a global score, even when separate results closer to failure favour a different model.

**What the saved results show.** The development figures use matched out-of-fold endpoints. The official figures use the same 100 last-observed endpoints per model.

| Check | LSTM | Stacking |
|---|---:|---:|
| Global development NASA score | 1,338,274,111 | 1,509,727,745 |
| Share of development NASA score from true RUL ≥ 125 | 99.993352% | 99.996453% |
| Development NASA score per endpoint, true RUL < 125 | 7.117 | 4.284 |
| Development RMSE, true RUL ≤ 30 (cycles) | 10.797 | 9.271 |
| Official NASA score | 589.214 | 365.647 |
| Official endpoints with positive signed error | 43% | 48% |
| Mean positive error on those official endpoints (cycles) | 15.274 | 11.818 |
| Official NASA score contributed by positive errors | 421.919 | 212.085 |

True RUL ≥ 125 accounted for 8,131 of 20,631 development endpoints and more than 99.99% of each model's total, including the two other baselines. Below 125 cycles, stacking had the lower score on the same 12,500 endpoints. It also had the lower RMSE on the 3,100 development endpoints at or below 30 cycles. On the official test the LSTM was late less often, but its positive errors were larger on average and contributed more asymmetric penalty.

**Refined interpretation.** Error frequency measures how often the model overestimates. Severity measures the size of those overestimates. The NASA score combines frequency, severity and a stronger penalty for late predictions of the same magnitude. These results establish a ranking on simulated FD001 under the recorded protocols. Operational reliability would require evidence about a maintenance decision rule and its consequences in the intended operating conditions. This entry records a scientific interpretation audit of a numerically correct observation. The development and official results were used for analysis of the frozen models.

**Verification by Codex.** The figures above were recomputed from `report/results/m4_development/predictions.csv` and `report/results/m4_official_test/predictions.csv`. Run this from the repository root with `cmapss-m4` activated. It reads only the saved prediction CSVs and performs no model fitting.

```powershell
@'
import pandas as pd
from report.m4_figures import RESULTS, nasa_by_cap, positive_error_summary
dev, test = [pd.read_csv(RESULTS / f"m4_{run}/predictions.csv")
             for run in ("development", "official_test")]
d = nasa_by_cap(dev)
print(d.assign(total=d.score_ge_125 + d.score_lt_125).to_string())
near = dev.loc[dev.RUL <= 30]
print(f"Near-failure development RMSE on {len(near)} endpoints:")
print((near[["m3_stacking", "lstm"]].sub(near.RUL, axis=0).pow(2).mean() ** .5).to_string())
t = nasa_by_cap(test)
print((t.score_ge_125 + t.score_lt_125).rename("official_NASA").to_string())
print(positive_error_summary(test)[["late_pct", "late_mean", "nasa_from_late"]].to_string())
'@ | python -B -
```

**Personal verification by Eden.** On 10 December 2026 I ran the saved-prediction check above from the repository root in the isolated `cmapss-m4` environment. My terminal results were as follows.

| Metric | Stacking | LSTM |
|---|---:|---:|
| Development NASA score share from true RUL ≥ 125 (%) | 99.996453 | 99.993352 |
| Development NASA score per endpoint below 125 | 4.283539 | 7.117316 |
| Near-failure development RMSE, true RUL ≤ 30 (cycles) | 9.271200 | 10.796824 |
| Official NASA score | 365.647143 | 589.213921 |
| Official overestimation frequency (%) | 48.0 | 43.0 |
| Mean positive error (cycles) | 11.818314 | 15.273523 |
| Official NASA penalty originating from positive errors | 212.084572 | 421.918732 |

The development score split used 8,131 endpoints with true RUL ≥ 125 and 12,500 below 125. The near-failure comparison used 3,100 endpoints. I reproduced both the development ranking reversal below the cap and the official result where the LSTM's lower overestimation frequency came with larger positive errors and a higher penalty. This closes my personal replication of the scientific interpretation audit on the saved FD001 predictions.
