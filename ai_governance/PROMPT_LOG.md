# PROMPT_LOG.md

High-stakes interactions with generative AI (Claude, Gemini, ChatGPT and Codex) used in the project.
Requirement: 4–6 entries in total, at least 1 per student. Trivial syntax lookups are not logged.

| ID | Owner | Module | Decision covered | Date |
|---|---|---|---|---|
| P1 | Sébastien | M1 – Data, EDA & validation protocol | EDA, preprocessing, leakage guardrails, validation plan | 2026-11-16 |
| P2 | Sébastien | M1 – Data, EDA & validation protocol | Hand-off package (reusable code, frozen folds, test-set lock) | 2026-11-16 |
| P3 | Jeongbin PAE | M2 – Standard-model benchmark & calibration | Model families, grouped tuning, `rul_cap` / `sample_weight` / `s14` calibration, then an audit pass | 2026-11-25 |
| P4 | Anna GOMES | M3 – Features and ensembles | Causal multi-scale feature engineering, in-pipeline feature selection, engine-grouped GridSearchCV & ensembles (Bagging, Voting, Stacking) | 2026-12-07 |
| P5 | Eden ELFASSY | M4 – Temporal deep learning and final evaluation | Read-only inspection, LSTM design and implementation, frozen FD001 evaluation, interpretation, documentation and AI audits | 2026-12-10 |
| P6 | Sébastien | Final report | Drafting of the group report `report/Report_Group_GOMES-ELFASSY-PAE-FRAYSSE.tex` from the delivered notebooks, READMEs and results | 2026-12-15 |

---

## P1 – Constrained EDA, preprocessing and validation plan (Sébastien, M1)

# ROLE
You are assisting a data science student (Module 1 owner) on an academic ML project.
You are an engineering accelerator, NOT an autonomous analyst: every number you state
must come from code you run on the data, and every decision must be justified.
If something is uncertain, say so explicitly instead of guessing.

# PROJECT CONTEXT
- Goal: predict the Remaining Useful Life (RUL, in flight cycles) of turbofan engines.
  Supervised regression on multivariate time series.
- Dataset: NASA C-MAPSS (Saxena et al., PHM08, 2008). Start with FD001 ONLY.
- Files (space-separated, no header, 26 columns):
  - train_FD001.txt: 100 engines, run-to-failure, 20,631 rows
  - test_FD001.txt: 100 other engines, truncated before failure
  - RUL_FD001.txt: true RUL at the LAST cycle of each test engine (100 values, in order)
- Column schema:
  1 unit_id | 2 cycle | 3-5 op_setting_1..3 | 6-26 sensor s1..s21
- Sensor names (Saxena et al. 2008, Table 2): s1 T2, s2 T24, s3 T30, s4 T50, s5 P2,
  s6 P15, s7 P30, s8 Nf, s9 Nc, s10 epr, s11 Ps30, s12 phi, s13 NRf, s14 NRc,
  s15 BPR, s16 farB, s17 htBleed, s18 Nf_dmd, s19 PCNfR_dmd, s20 W31, s21 W32.
  Use these names; do not invent physical meanings beyond them.
- Target: NOT in the file. For each train row: RUL = max(cycle of that unit) - cycle.

# HARD CONSTRAINTS (data leakage guardrails – non-negotiable)
1. NEVER open, explore, or use test_FD001.txt / RUL_FD001.txt for any EDA or
   preprocessing decision. The test set is used once, at final evaluation only.
2. NEVER split train/validation by rows. All splits must be BY ENGINE (unit_id),
   using GroupKFold or GroupShuffleSplit with groups=unit_id.
3. Any transformation that learns statistics (scaler, imputer, PCA, feature
   selection using the target) must be fitted on training folds only, inside a
   scikit-learn Pipeline. Descriptive EDA is done on train only.
4. Target-based choices (e.g., dropping features by correlation with RUL) are a
   leakage risk in CV: prefer target-free criteria (zero/near-zero variance), or
   state explicitly how the choice will be redone inside each CV fold.
5. Sliding windows (if proposed) must be built per engine, never crossing two units.
6. Fix random_state=42 everywhere. Use relative paths (e.g., data/raw/CMAPSSData/).

# TASK – proceed step by step, show code + output + interpretation for each step,
# and STOP after each part to let me validate before continuing.

## PART A – Load and inspect
A1. Load train_FD001 with explicit column names. Show shape, dtypes, first 5 rows.
A2. Check: missing values, duplicates, number of engines, cycles per engine
    (min / median / max + histogram of engine lifetimes).

## PART B – Data quality and statistics
B1. Descriptive statistics per column (mean, std, min, max, number of unique values).
B2. Identify constant and near-constant features (variance threshold, number of
    unique values). List them with the evidence (numbers) and propose to drop or keep.
B3. Outliers: per sensor, check with IQR rule AND z-score; distinguish true anomalies
    from normal degradation at end of life (outliers late in life may be signal,
    not noise). Do not remove anything without justification.
B4. Noise: plot 4–6 informative sensors vs cycle for 5 random engines (raw and with
    a rolling mean). Comment on noise level and degradation trend.

## PART C – Define variables and target
C1. Compute RUL. Plot sensor trends vs RUL (aligned at failure, RUL on x-axis
    decreasing to 0) for several engines.
C2. Discuss the piecewise-linear capped RUL (cap ~125–130 cycles, as in literature):
    show evidence from the data (when do sensors start to drift?) and give pros/cons.
    Keep both versions (capped/uncapped) available.

## PART D – Target distribution ("imbalance" for regression)
D1. This is regression, not classification: analyze the distribution of RUL values
    (histogram), the over-representation of high-RUL/healthy states, and its impact
    on errors near failure (the critical region). Propose how to handle it
    (capping, sample weighting, error analysis by RUL range).

## PART E – Correlation and redundancy
E1. Correlation of each sensor with RUL: Pearson AND Spearman (relationship is
    non-linear; justify which is more appropriate). Show a ranked table.
E2. Sensor–sensor correlation heatmap. Identify redundant groups (e.g., s9/s14).
E3. Multicollinearity: compute VIF on remaining sensors. State the implication
    for linear models vs tree models.

## PART F – Dimensionality reduction
F1. Propose a feature set with explicit justification per dropped feature
    (constant / redundant / uninformative).
F2. Optionally explore PCA (fitted on train only, inside a Pipeline): explained
    variance, and whether it helps or hurts interpretability. Recommendation only.

## PART G – Preprocessing proposal
G1. Summarize all preprocessing steps in a table:
    step | justification (with numbers from above) | fitted on what | leakage risk.
G2. Implement them as a scikit-learn Pipeline / reusable function (no fitting yet).

## PART H – Learning and testing plan
H1. Validation scheme: GroupKFold (k=5) by unit_id on train. Explain why a
    row-level split would leak, and DEMONSTRATE it: train a simple linear regression
    with (a) a random row split and (b) GroupKFold, and compare validation RMSE.
H2. Final evaluation protocol: predict RUL at the LAST cycle of each test engine,
    compare to RUL_FD001.txt (to be run later, not now).
H3. Metrics: RMSE (cycles) and the NASA asymmetric score
    S = sum(exp(-d/13)-1 if d<0 else exp(d/10)-1), d = predicted - true.
    Explain why late predictions are penalized more.
H4. Overfitting/underfitting controls: train vs validation error gap, learning
    curves (by number of engines), per-fold variance, bootstrap confidence intervals
    over engines.

# OUTPUT FORMAT
- A clean, sectioned Jupyter notebook (01_eda_preprocessing.ipynb), Markdown cells
  explaining each step in English.
- Every claim backed by a computed number or a plot (labeled axes, units, titles).
- At the end: (1) list of assumptions made, (2) list of "what could go wrong",
  (3) list of decisions for the next modules (selected features, RUL cap, split).
- List the library versions used (for requirements.txt).

# SELF-CHECK before answering each part
- Did I touch the test set? (must be NO)
- Is any statistic fitted on data that includes validation engines?
- Is every number computed, not estimated?
- Did I use any function/parameter I am not sure exists? If so, flag it.

## P2 – Hand-off package for the other modules (Sébastien, M1)
# CONTEXT
Module 1 (data, EDA, preprocessing, validation protocol) is finished in
notebooks/01_eda_preprocessing.ipynb. I now need to HAND OFF my work to the
Module 2 owner (baseline & standard models), so that he can train models
WITHOUT re-doing my work and WITHOUT any risk of data leakage.
Work in my project folder. Reuse the exact logic of the notebook: do not change
any decision (features, cap, window, baseline, folds) without telling me.

# DECISIONS TO ENCODE (already validated)
selected_features : ['s2','s3','s4','s7','s8','s9','s11','s12','s13','s15','s17','s20','s21']
dropped_features  : ['op_setting_1','op_setting_2','op_setting_3','s1','s5','s6','s10','s14','s16','s18','s19']
feature_step      : window=10, baseline_k=20
rul_cap           : 125
cv                : GroupKFold(n_splits=5), groups=unit_id
random_state      : 42

# STEP 0 – PRE-CHECKS (report results before writing the files)
1. Rolling-window features must be CAUSAL: computed per engine from the current
   and PAST cycles only (no center=True, no future cycles). Show the code line.
2. Per-engine baseline uses the engine's FIRST baseline_k cycles only. Define a
   fallback when an engine has fewer than baseline_k cycles (e.g., use all
   available cycles) and state it.
3. State explicitly how s9 enters the features (raw level, window slope,
   baseline deviation) and justify keeping it.
If any check fails, fix it, show before/after, and flag it for AI_AUDIT.md.

# STEP 1 – FILES TO CREATE
## src/preprocessing.py
- load_data(fd: str = "FD001", split: str = "train") -> pd.DataFrame
  Reads data/raw/CMAPSSData/{split}_{fd}.txt with sep=r"\s+", named columns.
- add_rul(df, cap: int | None = 125) -> pd.DataFrame
  Adds `RUL` (uncapped) and `RUL_capped`. Never drops the uncapped version.
- build_features(df, cfg) -> pd.DataFrame
  Causal per-engine features (window, baseline deviation). Purely row-wise /
  per-engine transformations with NO statistics learned across engines,
  so it is safe to apply before splitting.
- make_pipeline(model, cfg) -> sklearn.pipeline.Pipeline
  Everything that LEARNS statistics across engines (scaler, etc.) goes here,
  so it is fitted on training folds only.
- Docstrings in English, type hints, no hard-coded absolute paths.

## src/evaluation.py
- rmse(y_true, y_pred)
- nasa_score(y_true, y_pred): d = pred - true; sum(exp(-d/13)-1 if d<0 else exp(d/10)-1)
- error_by_rul_range(y_true, y_pred, bins=[0,25,50,75,100,125,inf]): RMSE + bias per range
- evaluate_last_cycle(model, fd="FD001"): loads test + RUL files, predicts on the
  LAST cycle of each test engine, returns RMSE and NASA score against the TRUE RUL.
  Docstring warning: call ONLY for final evaluation, never for model selection.

## config.json
All decisions above + data paths (relative) + the list of feature column names
produced by build_features.

## data/folds.csv
Columns unit_id, fold (0–4), generated ONCE by GroupKFold on train_FD001 with the
settings above. All modules must use this file so results are comparable.

## README_M1.md (English, short)
- What Module 1 delivers and where each file is.
- How to run: install, load, build features, get folds, fit a pipeline (a 10-line
  usage example training a LinearRegression with the folds, reporting RMSE vs
  RUL_capped AND vs true RUL).
- THE RULES for other modules:
  1. Never use test/RUL files except through evaluate_last_cycle() at the very end.
  2. Always split by engine using data/folds.csv.
  3. Anything that learns statistics goes inside make_pipeline (in CV folds).
  4. Always report error vs TRUE RUL and by RUL range, not only vs capped RUL.
- Key findings to start from: weighting did not help; all quick models are late
  (optimistic) in the 26–75 RUL range; row-level vs engine-level split RMSE from H1.

# STEP 2 – SANITY TESTS (run them and show the output)
- Reload with the new functions and check: 20,631 rows, 100 engines, same 13 features.
- Compare RUL / RUL_capped and the feature values with the notebook's outputs (must match).
- folds.csv: 100 engines, each in exactly one fold, 20 engines per fold.
- No engine appears in both train and validation for any fold.
- Run the README usage example end to end.
- Confirm that no file except evaluation.py reads test_FD001 or RUL_FD001.

# OUTPUT
List the files created, the results of steps 0 and 2, and any deviation from the
notebook. Do NOT ship pre-scaled data: only raw data + functions + config + folds.

---

## P3 – Standard-model benchmark, calibration and audit pass (Jeongbin PAE, M2)

**Goal.** Benchmark standard regressors against the Module 1 linear baseline and test the calibration questions left open by Module 1 (`rul_cap`, `sample_weight`, `s14`) without data leakage. This is the Week 2 milestone (baseline and initial results). Notebook: `notebooks/02_baseline_models.ipynb`.

**Tools.** Build session: Gemini (Google), which wrote the code of the notebook and README_M2.md. Audit pass: Claude (Anthropic), which checked the notebook, wrote the cells of Part H and the revised Part G, and drafted the corrected wording of these log entries. All code was run and reviewed by the module owner.

**Constraints written into the prompt (build session, Gemini):**
1. **Test-set lock.** Any call to `load_data("FD001", "test")` or any read of `RUL_FD001.txt` is prohibited.
2. **Engine-grouped splits.** The CV evaluation loop and `RandomizedSearchCV` must both use `splits = list(fold_splits(df, cfg))` from `data/folds.csv`, never a row-level K-fold.
3. **Pipeline encapsulation.** Every estimator is wrapped in `make_pipeline(est, cfg)`, so `StandardScaler` is fitted on training folds only.
4. **Multi-metric evaluation.** Report the true-RUL RMSE, the error near failure (`RUL <= 30`), the mid-life optimistic bias (`26-75`), a last-cycle RMSE and the asymmetric NASA score next to the capped RMSE.

**Do the constraints hold in the delivered code?** Checked during the audit pass: only `load_data("FD001", "train")` is called; every CV loop and the search use `splits`; every estimator goes through `make_pipeline`; the sample weights are computed from training-fold rows inside `evaluate_cv`. Constraint 4 was met literally but exposed two weak metrics (see below).

**Outcome (build session).** Linear baseline 18.07; tuned random forest 13.97, boosting 14.13, SVR 14.59 (mean of fold RMSE); cap, weights and `s14` studied in Parts D-E. All figures reproduce on an independent run (random forest 13.97).

**Follow-up (audit pass, 2026-11-25) – constrained audit prompt.** The notebook, the Module 1 hand-off and the draft log entries were given to Claude with the request to (a) check every number quoted in the logs against the notebook outputs, (b) look for leakage and for metrics used outside their valid range, and (c) test each claim with a number, not with an opinion.
- Verified: no leakage found; the 13.97 figure is reproduced; the manual `s14_mean10` equals `build_features` with 14 sensors (max difference 4e-12); boosting early stopping is on by default but never triggers here (all 5 folds reach `max_iter`).
- Found: three further problems (A4.2 to A4.4) and an inaccurate justification in the weights part of A4.1, which was reworded; the flaw A4.1 itself had been found earlier, before the audit pass with Claude. All are documented in `AI_AUDIT.md` and corrected in Part H of the notebook. The audit pass also drafted the corrected wording of these log entries and the appended cells of Part H, which is disclosed here.

**Human decisions after review.** Kept `rul_cap = 125` as the group's primary reference for comparability with Module 1 and the literature while carrying `110` as a documented alternative; selected `RF_tuned` (`13.97 ± 1.59` capped CV RMSE) as the Module 2 benchmark to present at the defence because it beats `SVR_tuned` (`-0.62`, 95% CI `[-0.90, -0.33]`) and the linear baseline (`-4.05`, `[-4.96, -3.16]`); and forwarded `s14_mean10` (`-0.17`, `[-0.36, 0.02]`, 4/5 folds improved) to Module 3 as a candidate feature rather than forcing a premature inclusion.

--------------------------------------------------------------------------------

## P4 – Causal multi-scale features, engine-grouped tuning & ensembles (Anna GOMES, M3)
**Goal.** Break through Module 2's single-window plateau (`13.97` capped CV RMSE on `RF_tuned`) by engineering strictly causal multi-scale temporal features, re-testing candidate sensor `s14`, running leakage-free feature selection inside pipelines, tuning four complementary model families (`HistGBDT`, `RF`, `SVR`, `Ridge`) with engine-grouped `GridSearchCV`, and benchmarking Bagging, Voting, and Stacking ensembles (LAB 6 Part II). Notebook: `notebooks/03_features_ensembles.ipynb`.
**Tools.** Build & reconciliation session: Gemini (Google), which scaffolded `notebooks/03_features_ensembles.ipynb`, drafted `README_M3.md`, and assisted with reconciling exact output metrics and `AI_AUDIT.md` (`A5.1–A5.2`). All cells were executed end-to-end (`Restart & Run All`) and audited by the module owner.
**Constraints written into the prompt:**
1. **Test-set lock.** Never call `load_data("FD001", "test")` or `evaluate_last_cycle()`; all experimentation uses `train_FD001` only (`20,631` rows, `100` engines).
2. **Frozen engine-grouped splits everywhere.** Every outer CV loop and `GridSearchCV` must pass `splits = list(fold_splits(df, cfg))` from `data/folds.csv`. Inside `StackingRegressor`, out-of-fold meta-features must be generated via explicit engine-grouped inner splits derived from `data/folds.csv` (zero `unit_id` overlap), never scikit-learn's default `cv=5` row split.
3. **Strict per-engine causality & pipeline encapsulation.** All multi-scale rolling features (`mean10`, `mean30`, `delta_10_30`, `std15`) must use past and current cycles per engine only (`min_periods=1`, no `center=True`), verified with a `0.0` future-truncation unit test at cycle 60. All scalers and `SelectFromModel` selectors must sit inside `scikit-learn` `Pipeline` objects fitted on training folds only.
4. **Module 2 audit carry-overs & uncertainty reporting.** Disable `HistGradientBoostingRegressor` internal random row early stopping (`early_stopping=False`) so `max_iter` is tuned cleanly on engine folds; report true-RUL RMSE, near-failure RMSE (`RUL <= 30`), mid-life bias (`26–75`), `NASA_per_row_le_90`, and 2,000-resample paired engine-level bootstrap 95% confidence intervals.
**Do the constraints hold in the delivered code?** Verified by executing the notebook end-to-end and inspecting every cell: only `load_data("FD001", "train")` is called; the future-truncation causality test passes (`max_causal_diff == 0.0`); the 13 baseline `sX_mean10` columns match Module 1's `build_features()` (`max_diff = 3.64e-12 < 1e-10`); every `StackingRegressor` inner split has zero `unit_id` overlap; and two AI flaws caught during development (`KeyError` from assuming `build_features` kept raw sensors, and row-level inner CV risk in `StackingRegressor`) are documented in `AI_AUDIT.md` (`A5.1–A5.2`).
**Outcome.** Reproducing Module 2 baselines (`M1_LinearRegression`: `18.07 ± 0.83`; `M2_RF_tuned`: `13.97 ± 1.43`), expanding to `F3_multiscale_14` (`56` causal features across the 13 core sensors + `s14`) improved `RF_tuned` to `13.55 ± 1.48` (`-0.40`, 95% CI `[-0.68, -0.13]`) and `HistGBDT_tuned` to `13.55 ± 1.49`. Aggressive in-pipeline `SelectFromModel` (`5.2–8.2` features retained) degraded accuracy (`SVR`: `13.52` → `15.34`), so all 56 features were retained. After engine-grouped `GridSearchCV`, `M3_Stacking_Ridge` achieved the best overall performance at **13.07 ± 1.30** capped CV RMSE (`13.13` pooled, `RMSE_RUL_le_30 = 9.28`, `NASA_per_row_le_90 = 4.64`), improving by **-0.91 cycles** (`95% CI [-1.48, -0.33]`) over `M2_RF_tuned` and **-4.96 cycles** (`95% CI [-5.60, -4.29]`) over `M1_LinearRegression`.
**Human decisions after review.** Retained all 56 features in `F3_multiscale_14` (including `s14`) after proving in-fold `SelectFromModel` underfits; selected `M3_Stacking_Ridge` (`13.07 ± 1.30`) as the primary Module 3 benchmark (with `M3_Voting_Uniform` at `13.08 ± 1.35` as a faster alternative); and forwarded the remaining mid-life optimistic bias (`+5.47` cycles in `26–75`) and `< 13.0` CV RMSE target to Module 4's deep sequence models before unlocking `evaluate_last_cycle()`.


--------------------------------------------------------------------------------

## P5 – Temporal deep learning and final evaluation (Eden ELFASSY, M4)

**Goal.** Test whether a compact sequence model improves FD001 remaining useful life (RUL) prediction beyond the M1 linear model, M2 random forest and M3 stack. Compare methods during development and then independently on the official NASA test using frozen settings.

**Tools and hand-off.** ChatGPT helped formulate the research question and methodology, justify the LSTM using Zheng et al., shape the implementation and documentation prompts sent to Codex, and explain evaluation and statistical uncertainty. Its review discussed the limits of the global development NASA score and helped develop verification procedures. Codex inspected the local repository in a read-only pass, then implemented the approved M4 sequence pipeline, baseline replay, tests and reproducible commands. It corrected the target-buffer issue, generated the notebook, figures and LaTeX section from saved results, and helped document both audits. Eden approved the design, ran the full experiments and reviewed the evidence. The three recorded prompts below preserve the instructions for inspection, implementation and documentation. [Zheng et al., 2017](https://doi.org/10.1109/ICPHM.2017.7998311)

**Constraints written into the prompts.**

1. **Reuse M1 and preserve the group work.** Use FD001, the 13 configured causal features and the five assignments in `data/folds.csv`. Reusing the engine folds keeps the comparisons consistent. The first inspection was read-only. Later changes added M4 and retained the shared evaluator's original interface. The baseline regression test checks that the ported M3 features match the historical function.
2. **Prevent temporal and engine-level leakage.** `src/sequence.py` builds 20-cycle windows within each engine, left-pads from the first available feature row, and keeps RUL and engine metadata outside the model input. The scaler fits unpadded rows from the relevant training engines only. Focused tests cover disjoint engines, future-data perturbation, window boundaries and train-only scaling.
3. **Separate stopping from evaluation.** In each outer fold, `lstm_fold` selects the epoch on 20 inner-validation engines distinct from both the 60 inner-training engines and the 20 outer-validation engines. It then resets the model and scaler, refits on all 80 outer-training engines for that epoch count, and scores the held-out engines.
4. **Freeze the protocol before official testing.** The approved design was one unidirectional CPU LSTM layer with 32 hidden units and 20 input cycles, inspired by the literature. Development used training data only. The separate final command checked the development manifest, refitted the frozen models, used the median selected epoch for the LSTM, and scored one last-observation prediction per official engine. The saved development and official manifests match.
5. **Compare aligned, useful metrics.** The shared evaluator aligns predictions by engine and cycle, with common nonnegative clipping. Development reports capped and uncapped RUL errors and distinguishes fold averages from pooled errors. Official evaluation uses uncapped RUL, RMSE, MAE and the NASA score. Paired 95% intervals resample whole engines using the same draws for each compared model. This retains within-engine dependence and conditions the uncertainty estimate on the fitted models.
6. **Limit computation and ground claims in evidence.** The implementation prompt excluded architecture searches and restricted Codex to focused tests and a two-epoch development-only smoke run. The documentation and audit used saved artifacts and arithmetic checks. Numerical claims come from matched endpoints and saved CSVs, and operational conclusions are limited to what those results support.

**Implementation and verification by Codex.** The 12 M4 tests and 11 M1 tests passed in the pinned CPU environment during implementation. The smoke run used six development engines and produced 64 aligned outer predictions over two total epochs. Its PyTorch warning exposed the read-only array conversion defect. Codex corrected the conversion, reran the smoke check, and later reran the focused regression successfully. A6 records the defect, correction and separate verification evidence.

**Personal accountability and experiment sequence.** I executed the full development experiment in my local terminal and reviewed the model comparisons with ChatGPT. After reviewing development and freezing the protocol, I executed the separate official test. The development runs selected epochs 9, 6, 1, 6 and 4, so the official LSTM refit used six epochs. I reproduced and checked the target conversion in A6, then ran the saved-prediction verification in A7. The code, tests and documentation were AI-assisted. I distinguish the runs and checks I performed from the implementation, tests and artifact checks performed by Codex.

**Outcome and critical assessment.** Stacking had development mean capped RMSE of 13.068 cycles versus 14.808 for the LSTM, and official uncapped RMSE of 15.926 versus 18.007. The paired official LSTM-minus-stacking RMSE difference was +2.081 cycles (95% interval [0.834, 3.429]). The lower global development NASA score for the LSTM was dominated by early-life endpoints with true RUL at or above 125. Below 125 cycles and on the official NASA score, stacking performed better. On the official test the LSTM overestimated less often, but its overestimates were larger on average and incurred more penalty. A7 records the refinement of the initial interpretation and my replication. The comparison answers the question for this fixed architecture and protocol, even though the LSTM did not outperform stacking. It cannot isolate the effects of architecture, feature representation or tuning, or establish aircraft safety from one simulated fleet. Development comparisons also retain historical selection optimism, and the bootstrap intervals do not account for refitting variability.

<details>
<summary>Original prompt 1 · Repository inspection</summary>

````text
# NASA C-MAPSS Machine Learning Project — M4 Repository Inspection

## 1. Project context

I am a fourth-year Aerospace & Defense engineering student at ESILV completing a group Machine Learning project based on the NASA C-MAPSS Turbofan Engine Degradation Simulation dataset.

Dataset source:
https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/

Our objective is to predict the Remaining Useful Life (RUL) of turbofan engines using multivariate sensor measurements collected over successive operating cycles.

This is a supervised regression problem applied to predictive maintenance in aerospace engineering.

The project is divided into four modules:

- M1 — Data & EDA: data loading, exploratory analysis, preprocessing, RUL calculation and engine-level splitting.
- M2 — Baseline & Standard Models: conventional regression models and hyperparameter optimization.
- M3 — Feature Engineering & Ensembles: temporal features, advanced models and ensemble learning.
- M4 — Deep Learning & Final Scientific Evaluation: my individual responsibility.

My three teammates have already implemented their respective modules. The existing repository contains their work.

My objective is to extend their pipeline with a scientifically justified temporal Deep Learning model, evaluate its performance, and compare it fairly with the previous modules.

I am new to Deep Learning. The eventual implementation must remain sufficiently simple and understandable for me to explain every function, library call, hyperparameter and methodological decision during an individual oral defense.

## 2. Current task: inspection only

Inspect the existing repository before proposing any implementation.

For this task:

- Do not modify or create any files.
- Do not install dependencies.
- Do not train or retrain models.
- Do not execute expensive computations.
- Do not refactor existing modules.
- Minimize unnecessary token and computational usage.

The objective is to understand the existing work and establish a reliable integration plan for M4.

## 3. Repository inspection order

Inspect the following files in priority order:

1. README_M1.md
2. README_M2.md
3. README_M3.md
4. config.json
5. requirements.txt
6. src/preprocessing.py
7. src/evaluation.py
8. data/folds.csv
9. tests/test_module1.py
10. notebooks/01_eda_preprocessing.ipynb
11. notebooks/02_baseline_models.ipynb
12. notebooks/03_features_ensembles.ipynb
13. ai_governance/CONTRIBUTIONS.md
14. ai_governance/PROMPT_LOG.md
15. ai_governance/AI_AUDIT.md

Also inspect the structure of the available raw datasets and existing report figures.

When reading notebooks, extract only relevant Markdown cells, source code and numerical outputs. Avoid large embedded images, base64 outputs and unnecessary metadata.

Do not print entire raw datasets.

## 4. Information to retrieve

### A. Existing project architecture

- Explain the repository structure.
- Summarize what has actually been implemented in M1, M2 and M3.
- Identify how these modules interact.
- Identify incomplete, missing or inconsistent components.

### B. Dataset and preprocessing

Determine:

- Available C-MAPSS subsets.
- Number of engines and observations.
- Dataset schema and column names.
- Selected sensors and removed variables.
- RUL calculation and any RUL clipping.
- Missing-value and outlier handling.
- Scaling or normalization methods.
- Existing preprocessing functions that M4 should reuse.

### C. Experimental protocol

Determine:

- How engines are assigned to training and validation sets.
- The purpose and structure of folds.csv.
- Whether group-based cross-validation is used.
- Random seeds and reproducibility settings.
- When and on which data preprocessing parameters are fitted.
- How the official NASA test set and RUL labels are used.
- Whether official test results have influenced any model selection decisions.

### D. Previous models and results

Identify:

- All implemented baseline and advanced models.
- Their hyperparameters and optimization procedures.
- Temporal features already implemented in M3.
- Ensemble methods.
- Evaluation metrics.
- Actual available training, validation and test results.
- Existing prediction files, tables and figures.

Do not invent missing experimental results.

Explain whether the existing results can be directly compared with a future Deep Learning model.

### E. Technical integration

Identify:

- Functions and classes that M4 can reuse.
- Their input and output formats.
- Existing dependency versions.
- Whether PyTorch, TensorFlow or another Deep Learning framework is already available.
- The smallest set of additional files needed for M4.

Prefer extending the existing architecture rather than building an independent pipeline.

### F. Methodological audit

Identify potential methodological errors or risks, with exact file paths and function or notebook cell references.

Pay particular attention to:

- Data leakage.
- Engine-level splitting.
- Preprocessing fitted before splitting.
- Target leakage.
- Temporal features using future observations.
- Windows mixing different engines.
- Incorrect RUL label alignment.
- Inconsistent RUL clipping.
- Unfair model comparisons.
- Hyperparameter selection using official test results.
- Reproducibility problems.

Distinguish confirmed problems from potential risks.

Do not fix anything during this inspection.

### G. AI governance

Inspect:

- CONTRIBUTIONS.md
- PROMPT_LOG.md
- AI_AUDIT.md

Summarize their current state, existing documented errors and what is missing for my individual M4 contribution.

Do not invent AI errors or claim that I personally verified something that I have not verified.

## 5. Proposed M4 scientific direction

The initial research question is:

Can a Deep Learning model exploiting temporal sensor measurements improve the accuracy and reliability of turbofan engine RUL prediction compared with conventional Machine Learning approaches?

The preferred starting candidate is a compact LSTM trained on historical sensor sequences.

A lightweight 1D-CNN may be considered if it is more compatible with the existing architecture or computational constraints.

Treat these architectures as candidates, not mandatory decisions.

Prioritize FD001. Additional subsets should only be considered if the necessary data, preprocessing and resources are available.

The eventual M4 implementation should ideally include:

- Temporal sliding windows.
- A compact and explainable Deep Learning architecture.
- Reproducible training.
- Early stopping based on validation performance.
- Training and validation learning curves.
- Fair comparison against M2 and M3.
- RMSE and MAE.
- Asymmetric NASA prognostics score.
- True versus predicted RUL trajectories.
- Residual and signed-error analysis.
- Engine-level bootstrap confidence intervals.
- Discussion of overfitting, generalization, uncertainty and failure modes.

The algorithm must eventually be justified using a relevant scientific paper.

Avoid unnecessary architecture complexity, extensive hyperparameter searches and redundant experiments.

## 6. Mandatory scientific guardrails

The following constraints must be respected:

- Split observations by engine, not randomly by individual cycle.
- Training and validation engines must be disjoint.
- Fit all learned preprocessing parameters on training data only, including within individual cross-validation folds.
- Temporal windows must never mix engines.
- Temporal windows must not include observations occurring after the prediction time.
- The target RUL and future failure information must not be used as input features.
- Official test RUL labels must never influence training, preprocessing, architecture selection or hyperparameter optimization.
- Compare models using identical test engines, target definitions and prediction endpoints.
- Explicitly document any handling of sequences shorter than the selected window size.
- Preserve the existing work of M1, M2 and M3.
- Do not fabricate results, references or AI governance entries.
- Use relative paths and reproducible settings.
- Prioritize scientific rigor over obtaining artificially favorable metrics.

## 7. Academic evaluation requirements

The project is evaluated according to the following official rubric:

Group deliverables — 14 points:

- Prompt Guardrails: 4 points.
- AI Error Auditing: 5 points.
- Reproducibility: 3 points.
- Scientific Report: 2 points.

Individual oral defense — 6 points:

- Code Ownership: 3 points.
- Statistical Rigor: 3 points.

Mandatory governance requirements:

- Four clearly assigned module owners in CONTRIBUTIONS.md.
- Four to six high-stakes AI interactions in PROMPT_LOG.md, with at least one per student.
- At least four genuine substantive AI errors identified, corrected and verified in AI_AUDIT.md, with at least one per student.
- Pinned dependencies, deterministic seeds where feasible and reproducible execution.
- Scientific discussion including uncertainty, confidence intervals and model failure modes.

Undisclosed AI usage, missing individual governance contributions, uncorrected data leakage and incorrect archive structure can result in substantial grading penalties.

The eventual code must be understandable by its individual owner.

## 8. Expected output

Return a concise technical inspection report structured as follows:

1. Repository architecture.
2. Actual implementation of M1, M2 and M3.
3. Dataset and preprocessing specifications.
4. Existing experimental protocol.
5. Existing model results and comparability.
6. Reusable functions and interfaces.
7. Confirmed methodological problems and potential risks.
8. AI governance status.
9. Recommended minimal M4 implementation plan.
10. Decisions requiring my approval before implementation.

Include precise file references and function names where relevant.

Clearly distinguish verified findings from assumptions and missing information.

Limit your analysis to files necessary for M4 integration. Keep your final response under 1,500 words.

Do not modify files, install dependencies, implement M4 or train any models yet.

Return the inspection report only.
````

</details>

<details>
<summary>Original prompt 2 · Approved implementation</summary>

````text
# M4 Implementation — Temporal Deep Learning and Final Scientific Evaluation

Proceed with M4 implementation based on your previous repository inspection and the decisions below.

The objective is to produce a scientifically rigorous, reproducible and understandable engineering project, rather than an unnecessarily complex Deep Learning implementation.

I am responsible for M4 and must be able to explain every function, hyperparameter, library call and statistical decision during my individual oral defense. I am new to Deep Learning.

## 1. Approved technical decisions

- Dataset: FD001 only.
- Framework: PyTorch, CPU execution.
- Environment: use an isolated virtual environment and verify compatibility with the current Python version and existing pinned dependencies.
- Architecture: compact unidirectional LSTM, one recurrent layer, 32 hidden units, scalar regression head.
- Input: 20-cycle sequences of the 13 causal preprocessed sensor features defined by M1.
- Reuse the existing M1 feature builder and configuration.
- Preserve the existing five engine-level folds.
- Training target: min(true RUL, 125).
- Loss: MSE. Scaling the target by 125 for numerical stability is allowed, provided that predictions are converted back to cycles before evaluation.
- Optimizer: Adam.
- Learning rate: 0.001.
- Batch size: 64.
- Maximum epochs: 40.
- Early stopping patience: 5.
- Random seed: 42.
- Short histories: left-pad with the first available preprocessed feature row, preserving prediction endpoints.
- Comparisons: linear regression baseline, M2 Random Forest and M3 stacking.
- Primary development metric: capped-RUL RMSE.
- Primary official test metric: uncapped true-RUL RMSE.

These are initial engineering choices, not claimed optimal hyperparameters.

Do not perform exhaustive hyperparameter searches or implement multiple neural architectures.

## 2. Scientific reference

Use the following verified reference to motivate temporal sequence learning:

Zheng, S., Ristovski, K., Farahat, A., and Gupta, C. (2017). Long Short-Term Memory Network for Remaining Useful Life Estimation. IEEE International Conference on Prognostics and Health Management, pp. 88–95.

DOI: 10.1109/ICPHM.2017.7998311

Clearly describe our model as a simplified implementation inspired by the paper. Do not claim exact reproduction of its architecture or experimental results.

## 3. Preserve the existing repository

Do not rewrite M1, M2 or M3.

Reuse existing functions whenever scientifically appropriate.

Prefer the following structure, adapting it to actual repository conventions:

- src/sequence.py
- src/deep_learning.py
- notebooks/04_deep_learning.ipynb
- tests/test_module4.py
- README_M4.md
- report/figures/
- report/results/

A small executable training/evaluation entry point may be added if needed to run experiments locally without Codex.

Keep functions short, explicit and educational. Avoid excessive abstraction, unnecessary classes, duplicated preprocessing, complex configuration frameworks and large generated code.

Only modify shared files where strictly necessary, preserving backward compatibility.

## 4. Environment and dependencies

Check the current Python environment and installed package versions.

Select a stable, compatible CPU PyTorch release and pin its exact version.

Preserve existing dependencies wherever possible. Do not silently downgrade or upgrade M1–M3 dependencies.

Use an isolated environment. Do not modify the global Python installation.

Document the exact installation and execution commands.

If dependency resolution fails, report the exact error and propose the smallest compatible change rather than attempting many installations.

Do not install CUDA, torchvision, torchaudio or other unnecessary packages.

## 5. Sequence construction

Construct sequences separately for each engine, ordered by cycle.

Each sequence must:

- Contain only current and past observations.
- Contain exactly 20 timesteps after padding.
- Contain the 13 approved preprocessed sensor features.
- Be associated with the RUL of its final cycle.
- Retain unit_id and cycle as evaluation metadata, not neural network inputs.
- Exclude RUL, failure cycle and future information from the input features.

Fit the scaler only on the unpadded feature rows belonging to the relevant training engines. Transform validation and test using the fitted training scaler.

Document sequence dimensions and include a small pedagogical example explaining the window and target alignment.

## 6. Training and validation protocol

Reuse the existing five frozen engine-level folds.

For each outer fold:

1. Reserve the existing 20 validation engines.
2. Create a deterministic inner engine-level training/validation split within the 80 outer-training engines.
3. Fit preprocessing only on the inner-training engines.
4. Train the LSTM and select the best stopping epoch using inner-validation capped-RUL loss.
5. Reinitialize the model.
6. Refit preprocessing and train the model on all 80 outer-training engines for the selected number of epochs.
7. Evaluate on the untouched outer-validation engines.
8. Save predictions, engine identifiers, cycle numbers, targets and relevant metrics.

Do not select architecture, window size or stopping epochs using outer-validation results or official NASA test results.

Use the same frozen LSTM configuration across outer folds.

Save inner learning curves and outer-fold results separately.

Report mean fold RMSE, fold variability and pooled out-of-fold RMSE without conflating them.

## 7. Comparison with previous modules

Reconstruct the exact documented linear regression baseline, M2 Random Forest and M3 stacking configurations using existing source and notebook definitions.

Do not silently substitute different hyperparameters.

If notebook-local functions must be extracted, preserve their behavior and document provenance.

Compare predictions using matching unit_id and cycle keys, identical targets and consistent prediction clipping.

For stacking, ensure that meta-model training uses grouped out-of-fold base-model predictions.

Report the existing selection optimism of M1–M3 honestly. The historical cross-validation scores are development results, not fully independent estimates.

Do not undertake expensive nested hyperparameter searches for previous modules.

## 8. Scientific evaluation

Implement and save:

- RMSE.
- MAE.
- Existing asymmetric NASA prognostics score, with verified sign convention.
- Mean signed prediction error.
- Error by true-RUL range.
- Learning curves.
- Out-of-fold RUL trajectories.
- Model comparison figures.
- Residual and signed-error analysis.
- Engine-level bootstrap 95% confidence intervals.

Use approximately 2,000 bootstrap replications with a fixed seed.

For paired comparisons, resample the same engines for both models.

Explain that the bootstrap intervals quantify evaluation uncertainty conditional on fitted models, not the complete variability of model training.

Report both capped and uncapped cross-validation errors.

Do not compare total NASA scores calculated using different numbers of prediction endpoints.

## 9. Independent official test protocol

Prepare a separate final evaluation command, but do not execute it during this implementation session.

The official NASA test must remain unused until model choices and comparison configurations are frozen and the development experiments have been reviewed.

For the final evaluation:

- Refit the approved models on all 100 training engines.
- For the LSTM, use a stopping epoch determined from development-only inner-validation results, with the aggregation rule documented in advance.
- Predict exactly once per official test engine, at its last observed cycle.
- Use only available historical sensor measurements.
- Verify engine identifiers and official RUL label alignment.
- Evaluate against uncapped NASA RUL labels.
- Apply consistent nonnegative prediction clipping.
- Save the prediction tables and metrics for all models.
- Compute paired bootstrap uncertainty on the official test engines.

Do not use the official test results to revise model selection or hyperparameters.

## 10. Mandatory tests and methodological audit

Add focused tests verifying:

- Training and validation engine IDs are disjoint.
- Sequence windows never mix different engines.
- Sequence construction is causal.
- Perturbing future observations cannot change earlier feature windows.
- Target alignment is correct.
- Left-padding is correct.
- Scaling is fitted exclusively on training engines.
- RUL and future failure information are excluded from features.
- Predictions have the expected shape.
- RMSE and NASA score calculations are correct on small manually verifiable examples.
- Evaluation predictions are aligned by engine and cycle.

Run existing M1 tests if possible without expensive computation.

Do not conceal failed tests or methodological problems.

## 11. AI governance

Preserve the existing governance documents and other students' contributions.

Update my M4 ownership and deliverable information in CONTRIBUTIONS.md.

Prepare a factual draft of my P5 PROMPT_LOG.md entry based on the actual repository inspection and implementation interaction. Preserve the actual prompt and constraints.

Do not invent an AI error for AI_AUDIT.md.

If a genuine substantive AI-generated mistake is discovered, provide the original problematic code or recommendation, the explanation, the proposed correction and a verification test.

Leave personal verification and authorship statements pending my review.

Document all substantial AI assistance honestly.

## 12. Deliverables and computational budget

Implement the M4 source code, notebook, tests, documentation and reproducible execution commands.

The notebook should be written in English and explain:

- Scientific objective.
- Input data and sequence construction.
- LSTM architecture.
- Training methodology.
- Hyperparameters.
- Evaluation.
- Limitations.

Run focused unit tests and a short smoke test using only a small development-data subset and a maximum of two training epochs.

Do not run the full five-fold experiment, expensive baseline retraining or official test evaluation in this Codex session.

Provide commands allowing me to execute these experiments independently in my local terminal.

Save results and figures so they can be inspected later without retraining.

Do not fabricate numerical outputs or write conclusions for experiments that have not yet been executed.

## 13. Final response

Return a concise implementation summary containing:

1. Files created and modified.
2. Architecture and data flow.
3. Tests executed and actual outcomes.
4. Confirmed methodological problems and corrections.
5. Remaining limitations.
6. Exact commands to activate the environment and run development experiments.
7. Separate official test evaluation command, clearly marked as not yet authorized for execution.
8. A short function-by-function guide for my oral defense.

Keep the implementation focused and minimize unnecessary token usage. Prioritize correctness, scientific rigor, reproducibility and educational clarity over model complexity.
````

</details>


### Documentation follow-up

**Scope and evidence.** Eden supplied both completed run directories for documentation. Codex verified their matching manifests and original hashes, recomputed metrics and paired RMSE intervals from the saved predictions, decomposed NASA score by true RUL range, and checked the largest positive LSTM test error. Codex produced publication figures and drafted and checked the executed notebook and LaTeX section. This pass used saved outputs and left the fitting, evaluation protocol, and saved experiments intact.

**Audit closeout.** A6 records Eden's independently reproduced conversion warning and corrected values separately from Codex's regression result. A7 preserves the sourced ChatGPT excerpts, the original safety qualification, and Eden's independently reproduced NASA score decomposition and signed-error results.

<details>
<summary>Original prompt 3 · Final scientific documentation and deliverables</summary>

````text
# M4 — Final Scientific Documentation and Deliverables

The complete M4 development experiment and independent official NASA FD001 test have now been successfully executed.

All actual results are available locally in:

- report/results/m4_development/
- report/results/m4_official_test/

The experimental phase is finished. Do not retrain the models, optimize hyperparameters, change the architecture, or use official test results to revise model selection.

Your task is now to finalize my M4 scientific and academic deliverables.

## 1. General requirements

- Inspect the actual source code, saved results, existing notebooks, README files and governance documents.
- Follow the official project requirements and grading rubric provided separately.
- Preserve the work of the other three module owners.
- Write all academic deliverables in English.
- Use actual numerical results exclusively.
- Do not fabricate experiments, citations, verification statements or conclusions.
- Keep the implementation and documentation understandable for an engineering student who must defend every methodological choice orally.
- Use a natural, concise scientific writing style. Avoid repetitive explanations, generic claims, promotional language and unnecessary decorative formatting.

## 2. Finalize the M4 notebook

Complete and verify notebooks/04_deep_learning.ipynb.

The notebook should present a coherent scientific investigation, including:

1. Research objective and motivation.
2. Relevant scientific literature.
3. Reuse of M1 preprocessing.
4. Temporal window construction.
5. LSTM architecture and trainable parameters.
6. Training configuration and hyperparameter justification.
7. Engine-level cross-validation protocol.
8. Inner validation and early stopping.
9. Development results.
10. Independent official test results.
11. Bootstrap confidence intervals.
12. Error analysis and failure modes.
13. Scientific discussion and limitations.
14. Conclusion.

Load the saved experimental results instead of retraining the models.

Execute the notebook using the existing environment where possible and ensure that its outputs and figures are visible when opened.

Clearly distinguish mean fold RMSE from pooled out-of-fold RMSE, capped targets from uncapped targets, and development results from official test results.

## 3. Scientific figures

Generate publication-quality figures from the existing saved predictions and metrics.

Use consistent typography, readable labels, appropriate legends, units and scientific captions.

Include:

- LSTM learning curves across the five inner-validation experiments.
- Representative out-of-fold RUL trajectories.
- Development model comparison.
- Official test RMSE and MAE comparison.
- Official test NASA Score comparison.
- Paired bootstrap confidence intervals for RMSE differences.
- Official predicted versus true RUL.
- Signed prediction error distributions.
- Performance by true RUL range.
- A concrete failure-mode example.

Select representative trajectory examples using a transparent, documented rule.

Export relevant figures as PDF and PNG in report/figures/, using M4-specific filenames. Avoid overwriting existing M1–M3 figures.

## 4. Scientific findings to investigate and discuss

Verify the following observations against the actual saved data before including them.

Official test results:

| Model | RMSE | MAE | NASA Score |
|---|---:|---:|---:|
| Linear regression | 18.857 | 15.455 | 611.891 |
| Random Forest | 16.759 | 12.869 | 449.558 |
| Stacking | 15.926 | 12.565 | 365.647 |
| LSTM | 18.007 | 14.190 | 589.214 |

The LSTM produced RUL overestimations for 43% of test engines, compared with 48% for stacking.

Nevertheless, stacking achieved better RMSE, MAE and NASA Score.

The paired bootstrap RMSE difference between LSTM and stacking was approximately +2.081 cycles, with a 95% confidence interval of [0.834, 3.429].

The RMSE differences between LSTM and linear regression or random forest were not statistically conclusive.

Discuss the distinction between error frequency and error severity.

Investigate the distribution and magnitude of positive errors using saved predictions.

Verify the failure case involving engine 40 and explain its operational significance without overstating the applicability of simulated results to real aircraft maintenance.

Also investigate why the LSTM obtained a better global NASA Score during development but not on the independent test.

In particular, quantify how much of the development NASA Score originates from observations with true RUL greater than or equal to 125 cycles, and discuss the exponential penalty and target-capping mismatch.

Do not claim that a lower global development NASA Score establishes greater operational safety.

## 5. Scientific discussion

Discuss plausible explanations for why the selected LSTM did not outperform stacking:

- Limited number of independent engine trajectories.
- Evidence of overfitting in learning curves.
- Compact network architecture.
- Restricted temporal window.
- Effectiveness of manually engineered multiscale features.
- Differences in hyperparameter optimization effort.
- Training loss not directly optimizing the asymmetric NASA Score.

Clearly distinguish observed evidence from hypotheses requiring further experiments.

Do not claim that deep learning is universally inferior to classical machine learning.

Explain the limitations of engine-level bootstrap confidence intervals, including their conditional nature and the absence of adjustment for multiple comparisons.

Discuss the historical selection optimism of the previous modules without misrepresenting their contributions.

## 6. LaTeX scientific report

Create a standalone, integration-ready LaTeX section:

report/sections/m4_deep_learning.tex

Also provide any necessary bibliography entries in a separate M4 bibliography file.

If an existing group LaTeX report is available, inspect its style and structure before writing. Otherwise, make the section compatible with a standard scientific article.

Do not create a competing full group report.

The section should contain:

- Deep learning methodology.
- Mathematical formulation of the RUL prediction task.
- Temporal input representation.
- LSTM architecture and parameter count.
- Training and validation methodology.
- Development results.
- Independent test comparison.
- Statistical uncertainty.
- Failure-mode analysis.
- Scientific discussion.
- Limitations and conclusion.

Use appropriate mathematical notation, cross-references, figure captions and compact scientific tables.

Explain the main LSTM equations where useful, while keeping the report proportionate to a four-module group project.

Use the actual scientific reference motivating our approach:

Zheng, S., Ristovski, K., Farahat, A., and Gupta, C. (2017). Long Short-Term Memory Network for Remaining Useful Life Estimation. DOI: 10.1109/ICPHM.2017.7998311.

Verify bibliography metadata before using it. Clearly identify our architecture as a simplified implementation inspired by the literature, not an exact reproduction.

Provide a minimal standalone LaTeX wrapper for previewing and compiling the M4 section without requiring the final group report.

Compile a preview PDF if a LaTeX compiler is available. If unavailable, provide the source files and exact compilation instructions.

## 7. AI governance

Preserve the existing contributions of the other module owners.

Finalize factual drafts of my M4 entries in:

- ai_governance/CONTRIBUTIONS.md
- ai_governance/PROMPT_LOG.md
- ai_governance/AI_AUDIT.md

Document the actual prompts, implementation assistance, methodological decisions and verification evidence.

Potential genuine audit cases include:

1. The read-only NumPy target-array issue encountered during the smoke test, its correction and regression test.
2. The risk of incorrectly interpreting the global development NASA Score as evidence of better operational reliability, subsequently investigated through RUL-range and signed-error analyses.

Verify the available evidence before documenting either case.

For the second case, preserve the original AI recommendation or interpretation only if it can be sourced from the actual interaction. Otherwise, leave a clearly marked placeholder for me to provide the original wording.

Do not invent an AI-generated mistake.

Do not claim that I personally verified something that I have not yet verified.

Provide simple commands or notebook cells allowing me to reproduce and personally validate the audit evidence.

Leave personal verification statements pending my review.

## 8. Reproducibility and final checks

Verify:

- All required dependencies are pinned and documented.
- M1–M3 compatibility is preserved.
- Saved experimental results are complete.
- The notebook executes from the documented environment without model retraining.
- The figures use the correct experimental datasets and targets.
- Numerical claims match the saved CSV files.
- All cited references are traceable.
- No official test information is used to modify training or model selection.

Preserve the original source-code hashes and experimental provenance.

Do not modify the trained model implementation or experimental protocol during this documentation task.

## 9. Final response

Provide a concise summary containing:

1. Files created or modified.
2. Notebook execution status.
3. Figures generated.
4. LaTeX report location and compilation status.
5. Main scientific conclusions.
6. Remaining limitations or blockers.
7. AI governance entries requiring my personal verification.
8. Exact remaining actions before final submission.

Keep token consumption reasonable. Prioritize completing the academic deliverables over producing lengthy terminal commentary or performing redundant experiments.
````

</details>

--------------------------------------------------------------------------------

## P6 – Drafting of the final group report (Sébastien)

**Goal.** Draft the final report (`report/Report_Group_GOMES-ELFASSY-PAE-FRAYSSE.tex` and `.pdf`) from the work already delivered, without inventing numbers or references. The Module 1 section (`report/sections/m1_data_preprocessing.tex`) was also drafted with Claude.

**Tools.** Claude (Anthropic). Every number in the report is listed with its source in `report/Report_Group_GOMES-ELFASSY-PAE-FRAYSSE_numbers.md`; the draft was reviewed and corrected before submission.

<details>
<summary>Original prompt (French)</summary>

````text
Contexte : je suis étudiant en A4 à l'ESILV (groupe ASD1 : Anna GOMES, Eden ELFASSY,
Jeongbin PAE, Sébastien FRAYSSE). Projet ML de groupe : prédiction du RUL (Remaining
Useful Life) des moteurs NASA C-MAPSS FD001. Il faut maintenant rédiger le rapport final
du groupe.

TÂCHE
Rédiger le rapport final complet du groupe : report/Report_Group_ASD1.pdf, en anglais,
en LaTeX (les consignes donnent +1 à +2 points pour un rapport en LaTeX), avec son
source .tex.

SOURCES À LIRE AVANT D'ÉCRIRE QUOI QUE CE SOIT (dans cet ordre)

1. Les consignes, dans mon dossier :
   C:\Users\sebas\OneDrive\Documents\Paris\ESILV\A4\machine_learning\project\
   - Project-Guidelines-ML-2026.pdf : structure attendue du rapport, critères, bonus/malus
   - PROJECT BRIEF GOVERNANCE POLICY.pdf : grille de notation, structure du .zip
   - LAB5-FullProject.pdf : attentes de la semaine 4 (rapport final)

2. Le début du rapport déjà rendu (« starting of the project », semaine 1), dans le
   même dossier :
   GOMES-ELFASSY-PAE-FRAYSSE-week1.pdf
   Reprends le cadrage métier et l'objectif qui y sont définis, en restant cohérent
   avec ce qui a réellement été fait ensuite.

3. Les sections de rapport déjà rédigées par des membres du groupe (ne les réécris pas,
   intègre-les telles quelles, en ne corrigeant que les raccords) :
   - Module 4 (Eden), sur GitHub : report/sections/m4_deep_learning.tex,
     report/sections/m4_references.bib, figures dans report/figures/
   - Module 1 (moi), dans mon dossier local :
     ...\project\rendu_final\Turbofan-Engine-Prognostics\report\sections\
     m1_data_preprocessing.tex et m1_references.bib, figures m1_*.png dans
     report\figures\
   Vérifie s'il existe d'autres sections (modules 2 et 3) avant de les rédiger.

4. Le travail réalisé :
   - Dépôt GitHub du groupe :
     https://github.com/GingaShift/Turbofan-Engine-Prognostics
     (notebooks/, README.md, README_M1.md à README_M4.md, ai_governance/, report/)
   - Version locale la plus récente :
     C:\Users\sebas\OneDrive\Documents\Paris\ESILV\A4\machine_learning\project\rendu_final\Turbofan-Engine-Prognostics
   ATTENTION : les notebooks 01 et 02 de rendu_final ont été réexécutés avec les versions
   de requirements.txt (scikit-learn 1.8.0) APRÈS le dernier commit GitHub, et quelques
   chiffres du module 2 ont été mis à jour (README_M2.md, AI_AUDIT.md, PROMPT_LOG.md).
   Pour les modules 1 et 2, rendu_final fait foi. Pour les modules 3 et 4, GitHub fait foi.
   Si une différence entre les deux versions te semble importante, signale-la-moi.

STRUCTURE
Suis la structure proposée dans Project-Guidelines-ML-2026.pdf (business scope,
formalisation, description des données et exploration, valeurs manquantes, déséquilibre,
outliers, découpage train/test, algorithmes et hyperparamètres, résultats et métriques,
sur/sous-apprentissage, comparaison avec la baseline, limites, discussion, conclusion,
références). Ajoute une courte section sur l'usage de l'IA qui renvoie à ai_governance/.
Le rapport doit être une synthèse rigoureuse : incertitudes et intervalles de confiance
quand ils existent, discussion honnête des modes d'échec, pas de texte générique.

RÈGLES
- N'invente aucun chiffre, aucun résultat, aucune référence. Chaque chiffre doit venir
  d'une sortie de notebook, d'un fichier de résultats (report/results/) ou d'un README.
  Donne-moi à part la liste des chiffres utilisés avec leur source (fichier + cellule
  ou section).
- Toute référence bibliographique doit exister et être vérifiée ; sinon ne l'ajoute pas.
- Si deux sources se contredisent, ne choisis pas : signale-le-moi. Exemple connu à
  traiter : le module 4 donne 17.00 ± 1.03 pour la régression linéaire du module 1,
  alors que le notebook 01 donne 18.07 ± 0.93 ; il faut expliquer la différence de
  protocole, pas la masquer.
- Quand tu compares deux chiffres, décris exactement ce qui change entre eux.
- N'ouvre pas et ne relance pas l'évaluation sur test_FD001.txt / RUL_FD001.txt :
  utilise uniquement les résultats officiels déjà calculés (report/results/m4_official_test/).
- Ne modifie aucun notebook, aucun code, aucun fichier existant ; crée seulement les
  nouveaux fichiers du rapport.
- Tout le rapport en anglais (sinon la note est divisée par 2).

ÉTAPES
1. Lis toutes les sources, puis propose-moi le plan détaillé du rapport (sections, qui
   a fait quoi, figures et tableaux prévus, longueur), et la liste des incohérences
   trouvées. Attends mon accord avant de rédiger.
2. Rédige le rapport en LaTeX, compile-le et vérifie qu'il n'y a ni erreur, ni
   référence manquante, ni figure qui déborde.
3. Rends-moi Report_Group_ASD1.pdf, le .tex, et la liste des chiffres avec leur source.
````

</details>
