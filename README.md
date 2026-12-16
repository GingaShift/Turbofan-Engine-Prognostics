# Turbofan Engine Prognostics

**Remaining Useful Life Estimation Using Machine Learning & Deep Learning**  
ESILV · Aerospace & Defense · Group ASD1 · 2026–2027

<a href="docs/turbofan.mp4">
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/turbofan.png">
    <source type="image/webp" srcset="assets/readme/turbofan.webp">
    <img width="100%" alt="Rotating 3D turbofan cutaway with compressor and turbine sensor stations, recorded FD001 training signals and a stacking RUL estimate" src="assets/readme/turbofan.gif">
  </picture>
</a>

**[Run the 3D viewer](showcase/README.md#run-the-viewer)** · [1440p film](docs/turbofan.mp4) · [GIF](assets/readme/turbofan.gif) · [4K still](docs/turbofan.png) · [Editable GLB](docs/turbofan.glb) · [Group report](report/Report_Group_GOMES-ELFASSY-PAE-FRAYSSE.pdf)

The animation replays 192 cycles of FD001 **training engine 001**. S03 and S04 are recorded simulated sensor channels, plotted on separate scales. The RUL curve is stacking’s saved out-of-fold estimate. Engine geometry, sensor locations and rotation are schematic and have no physical validation.

[![Python 3.14](https://img.shields.io/badge/Python-3.14-254d6a?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch CPU](https://img.shields.io/badge/PyTorch-CPU-254d6a?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.8-254d6a?style=flat-square&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![NumPy](https://img.shields.io/badge/NumPy-2.4-254d6a?style=flat-square&logo=numpy&logoColor=white)](https://numpy.org/)
[![pandas](https://img.shields.io/badge/pandas-3.0-254d6a?style=flat-square&logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-notebooks-254d6a?style=flat-square&logo=jupyter&logoColor=white)](https://jupyter.org/)
[![LaTeX](https://img.shields.io/badge/LaTeX-report-254d6a?style=flat-square&logo=latex&logoColor=white)](https://www.latex-project.org/)

[Overview](#research-overview) · [Pipeline](#research-pipeline) · [Team and notebooks](#team-and-notebooks) · [Results](#official-test-results) · [Figures](#scientific-figures) · [Reproducibility](#reproducibility) · [Repository](#repository-structure) · [Report](#scientific-documentation) · [AI governance](#ai-governance) · [References](#scientific-references)

## Research overview

Estimating the remaining useful life (RUL) of an engine can inform maintenance planning. An estimate that is too low can bring maintenance forward. An estimate that is too high can leave less time to act than expected. This study asks **whether a compact LSTM over recent sensor histories improves RUL estimation over conventional regressors and a multiscale ensemble**.

The benchmark is **NASA C-MAPSS FD001**, a simulated turbofan degradation subset with one operating condition and one fault mode. It includes **20,631 run-to-failure training cycles across 100 engines**, with 21 sensor channels and three operating settings per cycle. The official evaluation scores **100 test engines**, each at its last observed cycle. NASA Ames' Prognostics Center of Excellence provides the dataset. [Official NASA dataset repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)

## Research pipeline

![Four modules in sequence: data and preprocessing, classical machine learning, features and ensembles, and deep learning with final evaluation](assets/readme/research-pipeline.svg)

### Team and notebooks

| Module | Owner | Contribution | Notebook · hand-off |
|---|---|---|---|
| **M1 · Data Analysis & Preprocessing** | **Sébastien Fraysse** | Data audit, training RUL labels, 13 causal sensor features and five frozen engine-level folds. | [Notebook](notebooks/01_eda_preprocessing.ipynb) · [README](README_M1.md) |
| **M2 · Classical Machine Learning** | **Jeongbin Pae** | Benchmarks linear, Ridge, RF, SVR and boosting models. Tunes on engine folds and studies target capping and sample weights. | [Notebook](notebooks/02_baseline_models.ipynb) · [README](README_M2.md) |
| **M3 · Feature Engineering & Ensembles** | **Anna Gomes** | Builds 56 causal multiscale descriptors, compares ensembles and fits a Ridge meta-model on grouped out-of-fold predictions. | [Notebook](notebooks/03_features_ensembles.ipynb) · [README](README_M3.md) |
| **M4 · Deep Learning & Final Scientific Evaluation** | **Eden Elfassy** | Tests a one-layer, 32-unit LSTM on 20-cycle sequences. Replays frozen baselines and evaluates all four models on official FD001. | [Notebook](notebooks/04_deep_learning.ipynb) · [README](README_M4.md) |

Development uses the same five frozen outer engine folds. Feature windows use current and past cycles from a single engine, and scalers fit only on training engines. LSTM early stopping uses a separate inner engine split. Models train against RUL capped at 125 cycles and are evaluated against uncapped NASA labels in the independent test. [Configuration](config.json) · [Frozen folds](data/folds.csv)

## Official test results

All four models are scored on the same 100 test endpoints. RMSE and MAE are in cycles. The NASA score is summed over engines and penalizes an overestimate more heavily than an underestimate of the same size. Lower values are preferable for all three metrics.

| Model | RMSE ↓ | MAE ↓ | NASA score ↓ |
|---|---:|---:|---:|
| Linear Regression | 18.857 | 15.455 | 611.891 |
| Random Forest | 16.759 | 12.869 | 449.558 |
| **Stacking** | **15.926** | **12.565** | **365.647** |
| LSTM | 18.007 | 14.190 | 589.214 |

Stacking had the lowest error and NASA score under the tested conditions. In **2,000 paired whole-engine bootstrap draws**, the official RMSE difference for LSTM minus stacking was **+2.081 cycles** (95% interval **[0.834, 3.429]**). The corresponding intervals versus linear regression and random forest included zero. These intervals describe evaluation uncertainty conditional on the fitted models. [Saved metrics](report/results/m4_official_test/metrics.csv) · [Bootstrap intervals](report/results/m4_official_test/bootstrap_95ci.csv) · [Predictions](report/results/m4_official_test/predictions.csv)

The LSTM overestimated less often than stacking (**43% versus 48%**), but its average positive error was larger (**15.274 versus 11.818 cycles**). On the development set, rows with true RUL at or above 125 cycles contributed **over 99.99%** of each model’s global NASA score, and stacking had the lower score per endpoint below 125. This sensitivity makes the global development score a poor proxy for near-failure performance. The study answers a comparative research question for this LSTM, these baselines and simulated FD001. Its scope is limited by the single simulated operating condition, the capped training target and historical model selection on the development folds. [Score interpretation audit](ai_governance/AI_AUDIT.md) · [M4 scientific preview](report/m4_preview.pdf)

## Scientific figures

![Two horizontal bar charts comparing RMSE and MAE for the four models on official FD001](report/figures/m4_science_official_rmse_mae.png)

*Official last-observed endpoints. Stacking has the lowest RMSE and MAE.*

![Training and inner-validation curves for the five LSTM runs, with the selected stopping epoch marked](report/figures/m4_science_learning_curves.png)

*Epoch selection in the five inner-validation runs. The outer-validation engines are held out during this step.*

![Paired RMSE difference intervals from engine bootstrap resampling for development and official test predictions](report/figures/m4_science_paired_rmse.png)

*LSTM minus reference RMSE. Positive differences favor the reference model.*

![Signed error distributions and upper tails of positive errors on the official test](report/figures/m4_science_official_signed_errors.png)

*Official errors by sign and magnitude. Positive errors overestimate remaining life.*

## Reproducibility

The saved M4 runs used **Python 3.14.3 on Windows x64** with CPU PyTorch. From the repository root in PowerShell, create the isolated environment and install the pinned packages. The second requirements file adds the notebook and report tools.

```powershell
$m4Env = Join-Path $env:LOCALAPPDATA 'venvs/cmapss-m4'
py -3.14 -m venv $m4Env
& "$m4Env/Scripts/Activate.ps1"
python -m pip install -r requirements_m4.txt -r report/requirements_m4_docs.txt
python -m pip check
```

Verify the saved metrics and protocol hashes without fitting models.

```powershell
python -B -c "from report.m4_figures import load_run, verify_results; verify_results(load_run('development'), load_run('official_test'))"
```

Run instructions and the independent test protocol are documented in the [M4 hand-off](README_M4.md). The [development manifest](report/results/m4_development/run.json) and [official test manifest](report/results/m4_official_test/run.json) record the environment and protocol.

## Repository structure

| Path | Contents |
|---|---|
| [`data/`](data/) and [`config.json`](config.json) | Raw FD001 files, data provenance, frozen engine folds and feature configuration |
| [`notebooks/`](notebooks/) | Four module notebooks, from exploratory analysis to official comparison |
| [`src/`](src/) and [`tests/`](tests/) | Shared preprocessing, frozen baselines, LSTM, evaluation and validation tests |
| [`report/results/`](report/results/) and [`report/figures/`](report/figures/) | Saved predictions, metrics, uncertainty estimates and publication figures |
| [`report/sections/`](report/sections/) | Standalone M1 and M4 scientific text and bibliographies |
| [`docs/`](docs/) and [`showcase/`](showcase/) | Interactive Three.js viewer, read-only data export, editable model and rendering tools |
| [`ai_governance/`](ai_governance/) | Prompt traceability, AI audits and module ownership |

## Scientific documentation

The [group report](report/Report_Group_GOMES-ELFASSY-PAE-FRAYSSE.pdf) covers the four modules, from preprocessing to failure analysis. [LaTeX source](report/Report_Group_GOMES-ELFASSY-PAE-FRAYSSE.tex) · [Bibliography](report/Report_Group_GOMES-ELFASSY-PAE-FRAYSSE.bib)

The standalone [M4 preview](report/m4_preview.pdf) details the experimental protocol and uncertainty analysis. [Section](report/sections/m4_deep_learning.tex) · [References](report/sections/m4_references.bib) · [Wrapper](report/m4_preview.tex)

## AI governance

The [prompt log](ai_governance/PROMPT_LOG.md) records five numbered interactions and their methodological guardrails. The [AI audit](ai_governance/AI_AUDIT.md) documents the M4 tensor conversion correction (A6) and the separate scientific interpretation audit (A7). The [contributions record](ai_governance/CONTRIBUTIONS.md) distinguishes scientific ownership, personal verification and AI assistance.

## Scientific references

- Saxena, A., Goebel, K., Simon, D. and Eklund, N. (2008). *Damage Propagation Modeling for Aircraft Engine Run-to-Failure Simulation*. [IEEE paper](https://doi.org/10.1109/PHM.2008.4711414)
- Zheng, S., Ristovski, K., Farahat, A. and Gupta, C. (2017). *Long Short-Term Memory Network for Remaining Useful Life Estimation*. [IEEE paper](https://doi.org/10.1109/ICPHM.2017.7998311)
