# CONTRIBUTIONS.md

Group ASD1 | Project: Remaining Useful Life prediction of turbofan engines (NASA C-MAPSS FD001)

## Ownership matrix (one owner per module)

| Module | Owner | Main deliverables | Human design decisions | AI assistance (tool, where) | Defence |
|--------|-------|-------------------|------------------------|-----------------------------|---------|
| 1. Data, EDA, validation protocol | Sébastien FRAYSSE | `notebooks/01_eda_preprocessing.ipynb`, `src/preprocessing.py`, `src/evaluation.py`, `config.json`, `data/folds.csv`, `README_M1.md`, `tests/test_module1.py` | [[Sébastien: 13 sensors, cap 125, frozen engine folds, test-set lock]] | Claude: EDA drafting, hand-off code (PROMPT_LOG P1, P2; AI_AUDIT A1-A3) | 3 min, own module |
| 2. Baseline and standard models | Jeongbin PAE | `notebooks/02_baseline_models.ipynb`, `README_M2.md` | Choice of standard model families (`RF`, `HistGBDT`, `SVR`), engine-grouped search spaces, retention of `cap=125` (`110` as alternative), forwarding `s14` to M3, and bootstrap/test-like uncertainty reporting | Claude & Gemini: notebook drafting, statistical audit & output reconciliation (PROMPT_LOG P3; AI_AUDIT A4.1–A4.4) | 3 min, own module |
| 3. Features and ensembles | Anna GOMES | `notebooks/03_features_ensembles.ipynb`, `README_M3.md`, `report/figures/m3_model_comparison_and_trajectories.png` | Strictly causal multi-scale temporal feature set (`F3_multiscale_14`: `mean10`, `mean30`, `delta_10_30`, `std15`), inclusion of `s14`, rejection of aggressive `SelectFromModel` pruning, engine-grouped `GridSearchCV` grids, and ensemble architecture (`Bagging`, `Voting`, `Stacking` with engine-grouped inner CV) | Gemini: notebook & `README_M3.md` drafting, output reconciliation & audit logging (PROMPT_LOG P4; AI_AUDIT A5.1–A5.2) | 3 min, own module |
| 4. Deep learning and final evaluation | Eden ELFASSY | M4 source and tests, executed notebook, saved development and official runs, scientific figures, LaTeX section, and reproducibility instructions. See the file inventory below. | Approved the literature-based single-layer LSTM, 20-cycle sequences of 13 M1 features, frozen engine folds, inner engine-level early stopping, and the independent final comparison. | ChatGPT assisted with research design, prompt drafting and interpretation. Codex assisted with repository inspection, implementation, tests, reproducibility and scientific documentation. See P5, A6 and A7. | 3 min, own module |

### Module 4 scope and deliverables

**Scientific responsibility.** Eden led the FD001 hypothesis test of whether causal temporal learning could improve RUL prediction over linear regression, the M2 random forest and M3 stacking. The design adapted the LSTM approach described by Zheng et al. to a single layer with 32 hidden units and 20-cycle sequences of 13 M1 sensor features. The windows remain within one engine and use only current and past observations. The five frozen outer engine folds assess development performance. Within each fold, the scaler is fitted on training engines only and separate inner validation engines select the stopping epoch. A fresh fit then uses the outer training engines at that epoch count. The official evaluation ran independently after the protocol was frozen, using one matched last-observed cycle per engine and uncapped RUL labels. M4 quantified uncertainty with 2,000 paired whole-engine bootstrap resamples and examined signed error distributions, performance by true-RUL range and a concrete failure case. [Zheng et al., 2017](https://doi.org/10.1109/ICPHM.2017.7998311)

| Deliverable | Responsibility |
|---|---|
| `src/sequence.py`, `src/deep_learning.py` | Causal, padded sequence construction and train-only scaling. LSTM training, epoch selection and prediction in RUL cycles. |
| `src/m4_baselines.py`, `src/m4_results.py`, `src/run_m4.py` | Reproduce the three comparison models with engine-grouped stacking. Compute metrics, signed errors and bootstrap intervals. Run the separate development and official workflows and record their manifests. |
| `src/evaluation.py` | Shared extension for engine-and-cycle alignment, consistent nonnegative clipping, and one official evaluation pass with full trajectories. The existing tabular interface is supported. |
| `tests/test_module4.py` | Tests for causal windows, split isolation, train-only scaling, alignment, metric arithmetic, grouped stacking and the A6 target-buffer regression. |
| `notebooks/04_deep_learning.ipynb` | Executed scientific walkthrough with numerical outputs and ten embedded figures. |
| `report/results/m4_development/`, `report/results/m4_official_test/` | Saved evaluation manifests, predictions, metrics, signed errors, RUL-range tables and bootstrap intervals. Development also contains fold results and inner learning curves. |
| `report/m4_figures.py`, `report/figures/m4_science_*.png`, `report/figures/m4_science_*.pdf` | Results-only verification and generation of ten paired PNG and PDF scientific figures covering learning, comparisons, uncertainty and failure analysis. |
| `report/sections/m4_deep_learning.tex`, `report/sections/m4_references.bib`, `report/m4_preview.tex`, `report/m4_preview.pdf` | Integration-ready English M4 section and references, with a standalone LaTeX wrapper and compiled preview. |
| `README_M4.md`, `requirements_m4.txt`, `report/requirements_m4_docs.txt` | Reproduction and compilation commands, the isolated CPU PyTorch dependency pin, and pinned notebook and report tools. |
| `ai_governance/PROMPT_LOG.md` (P5), `ai_governance/AI_AUDIT.md` (A6 and A7) | Traceable prompts and guardrails, the technical conversion defect and correction, and the scientific interpretation audit. |

**Scientific outcome.** The LSTM achieved **18.007 cycles** official RMSE. Stacking led all three official metrics at **15.926 cycles RMSE**, **12.565 cycles MAE** and **365.647 NASA score**. The paired LSTM-minus-stacking RMSE difference was **+2.081 cycles**, with a 95% interval of **[0.834, 3.429]**. The LSTM overestimated less often (43% versus 48%), but its average positive error was larger (15.274 versus 11.818 cycles). High true-RUL endpoints dominated the lower global development NASA score. The result addresses the scientific hypothesis for the tested models and simulated FD001, with operational reliability requiring evidence beyond this benchmark.

## Shared work
- `requirements.txt` (pinned versions), repository structure, `ai_governance/` files: initial setup by Sébastien FRAYSSE (M1); `PROMPT_LOG.md`, `AI_AUDIT.md`, and `CONTRIBUTIONS.md` maintained sequentially by each module owner (Sébastien M1, Jeongbin M2, Anna M3, Eden M4)
- Planned English group report `report/Report_Group_ASD1.pdf`. The planned section leads are Sébastien for Introduction and Methodology, Jeongbin for Baselines and Calibration, Anna for Multi-Scale Features and Ensembles, and Eden for Deep Learning, Locked Test Evaluation and Conclusion. Eden is responsible for M4 integration and final report compilation. The standalone M4 preview is available at `report/m4_preview.pdf`.

## Workload balance
The planned division assigns one of four sequential modules to each owner (approximately 25% of project scope per person): Sébastien FRAYSSE (M1: EDA, preprocessing, frozen folds, core `src/` utilities), Jeongbin PAE (M2: standard tabular benchmarks, target/weighting ablations, statistical audit), Anna GOMES (M3: multi-scale causal feature engineering, engine-grouped `GridSearchCV`, and ensemble learning), and Eden ELFASSY (M4: deep sequence modeling, single locked test-set evaluation, and final report compilation). Personal execution and verification are attributed in the relevant prompt and audit entries.

## AI use statement
Modules 1–3 recorded their AI assistance, prompts, and owner checks in `PROMPT_LOG.md` and `AI_AUDIT.md`.

**ChatGPT.** Helped Eden formulate the research question and prompts, justify the LSTM design, interpret scores and uncertainty, and develop the verification procedures. The A7 entry preserves the original interpretation and its qualifications.

**Codex.** Inspected the repository, implemented the approved M4 design with tests and reproducible commands, corrected the read-only array conversion, and produced the notebook, figures and LaTeX documentation from saved results. Codex ran the focused implementation checks and smoke run, including the additional A6 regression execution. P5 documents this assistance alongside Eden's scientific decisions.

**Eden's personal verification, 10 December 2026.** Eden executed the full development experiment in the local `cmapss-m4` environment, reviewed the model comparisons with ChatGPT, and executed the independent official test after that review with the protocol frozen. Eden personally reproduced the read-only NumPy warning and verified the corrected conversion (A6). Eden then ran the saved-prediction verification command and obtained the numerical evidence recorded in A7. These statements describe the specific runs and checks performed by Eden.
