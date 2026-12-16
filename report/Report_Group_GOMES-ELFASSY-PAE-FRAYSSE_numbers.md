# Numbers used in Report_Group_GOMES-ELFASSY-PAE-FRAYSSE and their sources

Cell numbers count every cell of the notebook from 0, text cells included. 
Notebook 03 is the version executed with scikit-learn 1.8.0. Each value was searched for automatically in the cell or file given. The abstract, Table 1 and the conclusion reuse numbers listed under Sections 3 to 8. Values are rounded to the precision shown in the report.

| Section | Value(s) | Meaning | Source |
|---|---|---|---|
| 3 | 20,631 rows, 26 columns | training file size | `notebooks/01_eda_preprocessing.ipynb`, cell 6 |
| 3 | 0 missing, 0 duplicates | data quality | `notebooks/01_eda_preprocessing.ipynb`, cell 11 |
| 3 | 128, 362, 199, 206.3, 46.3 | lifetime min, max, median, mean, SD | `notebooks/01_eda_preprocessing.ipynb`, cell 13 |
| 3 | 7 constant columns, s6 | constant / near-constant | `notebooks/01_eda_preprocessing.ipynb`, cell 21 |
| 3 | 98.0% | share of the main s6 value (20225 / 20631) | `notebooks/01_eda_preprocessing.ipynb`, cell 24 |
| 3 | 20.2% | rows in the last 20% of life; s6 rare value 0% there | `notebooks/01_eda_preprocessing.ipynb`, cell 23 |
| 3 | 88-100%, 91.5-100% | outliers (IQR, z) in the last 20% of life | `notebooks/01_eda_preprocessing.ipynb`, cell 29 |
| 3 | 1/3.8, 1/7.7 | noise / drift | `notebooks/01_eda_preprocessing.ipynb`, cell 36 |
| 3 | 70%, 57% | engines where s9, s14 rise | `notebooks/01_eda_preprocessing.ipynb`, cell 36 |
| 3 | 1394.4, 1410.4, 4.1 | s4 starting level range, in noise SD | `notebooks/01_eda_preprocessing.ipynb`, cell 35 |
| 3 | 0.010, 91 pairs, 0.963 | residual correlation; r(s9,s14) | `notebooks/01_eda_preprocessing.ipynb`, cell 67 |
| 3 | 0.09, 0.16, 0.40, 1.99, 5.91 | health index at RUL 200, 150, 125, 50, 0 | `notebooks/01_eda_preprocessing.ipynb`, cell 42 |
| 3 | 130; 108-156; 94-184; 139; 120 | drift onset, k = 3, 2, 4 | `notebooks/01_eda_preprocessing.ipynb`, cell 46 |
| 3 | 128.5-133 | onset median per training fold | `notebooks/01_eda_preprocessing.ipynb`, cell 47 |
| 3 | 38.9%, 68.9, 41.7, 54%, 18.5, 92%, 42 | effect of caps 125, 90, 160 | `notebooks/01_eda_preprocessing.ipynb`, cell 50 |
| 3 | 39.4%, 100 rows per RUL | rows at the cap; rows per RUL value below 128 | `notebooks/01_eda_preprocessing.ipynb`, cell 53 |
| 3 | +20.5, +11.9 | bias, RUL 26-50, raw-sensor probe | `notebooks/01_eda_preprocessing.ipynb`, cell 58 |
| 3 | 14.57, 9.10, 14.83, 20.23; 38% | boosting without / with weights: NASA per row, RMSE at RUL >= 125 | `notebooks/01_eda_preprocessing.ipynb`, cell 57 |
| 3 | 0.018, 0.52-0.82 | settings-sensor correlation; sensor autocorrelation | `notebooks/01_eda_preprocessing.ipynb`, cell 73 |
| 3 | 17.8, 17.3, 1.9, 2.3, 6.0 | variance inflation factors | `notebooks/01_eda_preprocessing.ipynb`, cell 70 |
| 3 | 0.322, 0.75, 0.718 | Spearman: s9 pooled, s9 within engine, best sensor | `notebooks/01_eda_preprocessing.ipynb`, cell 64 |
| 3 | +1.24, +2.45, +0.02, -0.01 | RMSE change when s9 and s14, or s14 alone, are dropped | `notebooks/01_eda_preprocessing.ipynb`, cell 76 |
| 3 | 64.3%, 15.0%, 7 components | PCA | `notebooks/01_eda_preprocessing.ipynb`, cell 80 |
| 3 | -0.765 | Spearman of PC1 with RUL | `notebooks/01_eda_preprocessing.ipynb`, cell 81 |
| 3 | 0 and 0 | causality and isolation tests | `notebooks/01_eda_preprocessing.ipynb`, cell 87 |
| 3 | 98.4% | nearest training row from the same engine | `notebooks/01_eda_preprocessing.ipynb`, cell 92 |
| 3 | 30 of 100 engines | folds that differ with scikit-learn 1.8.0 | `notebooks/01_eda_preprocessing.ipynb`, cell 94 |
| 3 (Table 3) | Linear regression ; 21.50 ; 21.72<br>Histogram gradient boosting ; 14.97 ; 19.66<br>k-nearest neighbours (k=5) ; 8.26 ; 22.35 | row split against engine folds | `notebooks/01_eda_preprocessing.ipynb`, cell 91 |
| 3 | 1.38, 3.22 | late / early penalty ratio at 5 and 50 cycles | `notebooks/01_eda_preprocessing.ipynb`, cell 97 |
| 3 (Table 4) | Linear regression ; w=1, k: --- ; 21.49 ; 21.68 ± 1.55 ; 20.94 ; 9.73<br>w=10, k: --- ; 21.45 ; 21.72 ± 1.61 ; 21.30 ; 10.12<br>w=10, k=20 ; 17.52 ; 18.07 ± 0.93 ; 23.29 ; 5.91<br>Gradient boosting ; w=1, k: --- ; 16.35 ; 18.72 ± 0.77 ; 11.00 ; 14.24<br>w=10, k: --- ; 12.02 ; 19.66 ± 0.85 ; 11.26 ; 20.50<br>w=1, k=20 ; 11.88 ; 15.56 ± 1.24 ; 11.32 ; 5.50<br>w=10, k=20 ; 8.02 ; 14.72 ± 1.76 ; 10.86 ; 4.40 | preprocessing ablation | `notebooks/01_eda_preprocessing.ipynb`, cell 100 |
| 3 | 131.0, 128.2, 137.6 | largest out-of-fold predictions | `report/results/clipping_check.csv` |
| 4 (Table 5) | Linear regression (baseline) ; 17.52 ; 18.07 ± 0.93 ; 23.29 ; +16.62 ; 81.4<br>Random forest, default ; 2.73 ; 14.55 ± 1.81 ; 10.78 ; +4.42 ; 59.1<br>Boosting, default ; 8.02 ; 14.72 ± 1.76 ; 10.86 ; +4.38 ; 57.6<br>SVR, initial (C=10, epsilon=1) ; 12.66 ; 14.60 ± 1.60 ; 10.78 ; +3.58 ; 56.5 | default models | `notebooks/02_baseline_models.ipynb`, cell 5 |
| 4 (Table 5) | Ridge, tuned ; 17.64 ; 17.89 ± 0.82 ; 22.86 ; +17.24 ; 82.2<br>Random forest, tuned ; 9.98 ; 13.97 ± 1.59 ; 10.42 ; +5.75 ; 64.6<br>Boosting, tuned ; 12.41 ; 14.13 ± 1.55 ; 10.83 ; +5.58 ; 62.8<br>SVR, tuned (C=5, epsilon=0.5) ; 13.01 ; 14.59 ± 1.52 ; 10.55 ; +3.74 ; 56.8<br>min. 15 rows per leaf, depth 10; 7 leaves, min. 100 rows per leaf; 30, 15, 15, 20 candidates | tuned models; 30, 15, 15, 20 candidates | `notebooks/02_baseline_models.ipynb`, cell 7 |
| 4 | 11.8, 4.0, 0.6 | train-validation gaps and gain of the forest | Derived: 14.55-2.73, 13.97-9.98, 14.55-13.97 (Table 5) |
| 4 | -0.62 [-0.90,-0.33]; -0.16 [-0.44,0.08]; -4.05 [-4.96,-3.16]; -0.17 [-0.36,0.02]; -1.44 [-1.85,-1.03]; +0.09 [-0.11,0.25]; -1.11 [-1.21,-1.01]; +0.11 [-0.14,0.32]; -1.75 [-1.95,-1.55]; 4 of 5 folds | paired bootstrap differences | `notebooks/02_baseline_models.ipynb`, cell 24 |
| 4 (Table 6) | 90 ; 9.34 ; 10.36 ; 14.17 ; +3.13 ; 2.40<br>100 ; 10.58 ; 10.44 ; 14.06 ; +4.30 ; 2.92<br>110 ; 11.86 ; 10.43 ; 14.64 ; +5.02 ; 3.54<br>115 ; 12.53 ; 10.43 ; 15.07 ; +5.32 ; 3.92<br>125 ; 13.97 ; 10.42 ; 16.08 ; +5.75 ; 4.78<br>weights 1.5, 40, 60 (factor 2); RMSE at RUL <= 30 from 10.36 to 10.44 | caps and weight functions | `notebooks/02_baseline_models.ipynb`, cell 9 |
| 4 (Table 6) | last column: 2.40, 2.92, 3.54, 3.92, 4.78 | NASA per row, true RUL <= 90 | `notebooks/02_baseline_models.ipynb`, cell 21 |
| 4 | 13.78 | RMSE with s14 | `notebooks/02_baseline_models.ipynb`, cell 11 |
| 4 | 20.0 [18.0,22.1]; 16.3 [14.2,18.6]; 1,000 draws; cycle 31 | test-like check | `notebooks/02_baseline_models.ipynb`, cell 18 |
| 5 | 56 features; difference 0 at cycle 60 | feature set and causality test | `notebooks/03_features_ensembles.ipynb`, cell 7 |
| 5 (Table 7) | Base features ; 13 ; 13.97 ; 10.42 ; 14.23 ; 10.75<br>with s14 ; 14 ; 13.78 ; 10.35 ; 14.13 ; 10.51<br>Multiscale, 13 sensors ; 52 ; 13.69 ; 9.82 ; 13.57 ; 9.44<br>Multiscale, 14 sensors ; 56 ; 13.55 ; 9.87 ; 13.55 ; 9.34<br>-0.40 [-0.68, -0.13] | feature ablation | `notebooks/03_features_ensembles.ipynb`, cell 8 |
| 5 | 0.05, 15, 30 | boosting reference setting of notebook 03 | `notebooks/03_features_ensembles.ipynb`, cell 5 |
| 5 | 5.2, 8.2, 13.52, 15.34, 14.71 | feature selection | `notebooks/03_features_ensembles.ipynb`, cell 10 |
| 5 (Table 8) | Ridge (alpha=500) ; 17.67 ; 22.56 ; +16.79 ; +3.65 [2.51, 4.82]<br>Random forest (depth 12) ; 13.55 ; 9.85 ; +5.62 ; -0.41 [-0.70, -0.11]<br>SVR (C=10, epsilon=0.5) ; 13.48 ; 10.57 ; +5.35 ; -0.52 [-1.31, 0.28]<br>Boosting (rate 0.03, 200 trees) ; 13.45 ; 9.28 ; +4.91 ; -0.51 [-1.09, 0.14] | tuned single models | `notebooks/03_features_ensembles.ipynb`, cell 12 |
| 5 (Table 8) | Bagged SVR ; 13.50 ; 10.70 ; +5.36 ; -0.51 [-1.29, 0.29]<br>Voting, weighted ; 13.12 ; 9.35 ; +5.27 ; -0.85 [-1.33, -0.34]<br>Voting, uniform ; 13.08 ; 9.40 ; +5.29 ; -0.89 [-1.39, -0.37]<br>Stacking ; 13.07 ; 9.28 ; +5.47 ; -0.91 [-1.48, -0.33]<br>62.0%; 15 SVR copies | ensembles | `notebooks/03_features_ensembles.ipynb`, cell 14 |
| 5 (Table 8, Figure 4) | last column of Table 8; -0.40 [-0.77, -0.01]; 4.96 (Section 7.1); 64.6% | paired bootstrap; 64.6% late for the forest | `notebooks/03_features_ensembles.ipynb`, cell 16 |
| 6 | 6016, 33, 6049 | LSTM parameters | `notebooks/04_deep_learning.ipynb`, cell 5 |
| 6 | 9, 6, 1, 6, 4; 6 epochs | selected epochs | `notebooks/04_deep_learning.ipynb`, cell 7 |
| 6 | 20, 32, 64, 0.001, 40, 5, 42 | LSTM settings | `report/results/m4_official_test/run.json` |
| 6 (Table 9) | Linear regression ; 17.00 ± 1.03 ; 17.02 ; 50.14 ± 1.97 ; 50.17<br>Random forest ; 13.97 ± 1.59 ; 14.04 ; 46.95 ± 2.03 ; 46.98<br>Stacking ; 13.07 ± 1.45 ; 13.13 ; 46.43 ± 1.95 ; 46.47<br>LSTM ; 14.81 ± 2.33 ; 14.95 ; 47.07 ± 1.70 ; 47.09 | development RMSE | `notebooks/04_deep_learning.ipynb`, cell 9 |
| 6 (Table 10) | Linear regression ; 18.857 ; 15.455 ; 611.891 ; 55<br>Random forest ; 16.759 ; 12.869 ; 449.558 ; 54<br>Stacking ; 15.926 ; 12.565 ; 365.647 ; 48<br>LSTM ; 18.007 ; 14.190 ; 589.214 ; 43 | official test | `notebooks/04_deep_learning.ipynb`, cell 13 |
| 6 | +2.081 [0.834,3.429]; -0.850 [-2.664,0.848]; +1.248 [-0.269,2.902] | paired official differences | `notebooks/04_deep_learning.ipynb`, cell 15 |
| 6 | 12.99, 8.03, 33.69, 26.12, 421.92, 212.08 | late errors (median, 90th percentile, score) | `notebooks/04_deep_learning.ipynb`, cell 17 |
| 6 | 8,131; 12,500; 11; 99.993%; 99.996%; 7.12; 4.28 | score on either side of the cap | `notebooks/04_deep_learning.ipynb`, cell 19 |
| 6 | cycle 133, RUL 28, 71.56, 43.56, 56.78, 28.78, 76.91 | engine 40 | `notebooks/04_deep_learning.ipynb`, cell 21 |
| 6 | 13.1% | share of engine 40 in the LSTM score | `notebooks/04_deep_learning.ipynb`, cell 20 |
| 6 | 1.338e9, 1.510e9 | global development NASA score | `report/results/m4_development/metrics.csv` |
| 6 | 7 and 145 | range of the official labels | `report/results/m4_official_test/predictions.csv`, column RUL, minimum and maximum |
| 7.1 (Table 11) | 18.07 +/- 0.93, 17.00 +/- 1.03, 18.09, 17.02, 23.29, 17.10 | effect of clipping | `report/results/clipping_check.csv`, produced by `report/clipping_check.py` |
| 7.1 | 4.2%, 99.9% | negative predictions, share at RUL <= 30 | `report/results/clipping_check.csv`, produced by `report/clipping_check.py` |
| 7.1 | 3.0, 3.9 | pooled gain over the linear model, clipped | Derived: 17.021-14.038 and 17.021-13.131 (`report/results/m4_development/metrics.csv`, rmse_capped) |
| 7.2 (Table 12) | cross-validation columns:<br>Linear ; 17.00 ± 1.03 ; 17.02 [15.98, 18.00] ; 18.86 [16.62, 21.18] ; 612 [436, 829] ; 55<br>Random forest ; 13.97 ± 1.59 ; 14.04 [12.48, 15.47] ; 16.76 [14.24, 19.47] ; 450 [287, 665] ; 54<br>Stacking ; 13.07 ± 1.45 ; 13.13 [11.97, 14.21] ; 15.93 [13.83, 17.98] ; 366 [265, 487] ; 48<br>LSTM ; 14.81 ± 2.33 ; 14.95 [13.39, 16.50] ; 18.01 [15.71, 20.24] ; 589 [383, 845] ; 43 | cross-validation | `report/results/m4_development/bootstrap_95ci.csv`, rows without reference |
| 7.2 (Table 12) | official test columns, same rows as above | official test | `report/results/m4_official_test/bootstrap_95ci.csv`, rows without reference |
| 7.2 | 0.83, 2.9 | official RMSE gaps: forest - stacking, linear - stacking | Derived: 16.759-15.926 and 18.857-15.926 (Table 10) |
| 7.3 (Figure 8) | 12.10/11.92, 13.24/13.11, 9.87/9.85; +3.42/+5.54, +3.71/+7.37; 14.99, 19.23; -23.2 to -27.6; n = 19, 14, 10, 11 | official errors by RUL range | `report/results/m4_official_test/by_rul_range.csv` |
| 7.5 | 27.7%, 23.1%, 0.07 | RMSE reduction; gap to the target | Derived: 1-13.0675/18.0724; 1-13.0675/16.9964; 13.07-13 (`report/results/clipping_check.csv`, `report/results/m4_development/rmse_summary.csv`) |
| 7.5 (Table 13) | 1.51e9, 2.27e9 | NASA score, all rows | `report/results/m4_development/metrics.csv` |
| 7.5 (Table 13) | 4.28, 7.59; > 99.99% | NASA per row below 125; share beyond the cap | `notebooks/04_deep_learning.ipynb`, cell 19 |
| 7.5 (Table 13) | 62.0%, 81.4%, +5.47, +16.62 | late share and bias, RUL 26-75 | `notebooks/03_features_ensembles.ipynb`, cell 16 |
| 7.5 | < 13 cycles, >= 28%, 18.07 | week-1 objectives | `GOMES-ELFASSY-PAE-FRAYSSE-week1.pdf`, Section 5 |
| 7.5 | 16.14; 130 | published LSTM result; cap on test labels | Arunan et al., arXiv:2401.04351 (comparison table); secondary source, the paper of Zheng et al. was not read |
| 8 | 64%, +3.75 | stacking, RUL 0-25, cross-validation | `report/results/m4_development/by_rul_range.csv` |
| 8 | 28.8 to 43.6 | error of the four models on engine 40 | `notebooks/04_deep_learning.ipynb`, cell 21 |
| 8 | 31 cycles | shortest official test trajectory | `report/results/clipping_check.csv`, read from the saved official predictions |
| 5 (Figure 4) | -0.17 [-0.36, 0.02]; -0.28 [-0.46, -0.09]; -0.40 [-0.68, -0.13] | forest with richer features (figure built by report/report_figures.py) | `notebooks/03_features_ensembles.ipynb`, cell 8 |
| 4 | 0.18 | change of the linear RMSE with Ridge | Derived: 18.07-17.89 (Table 5) |
| 5 | 3.7, 5.8 | late bias of the three tuned non-linear models | Derived: 3.74 and 5.75 rounded (Table 5) |
| 7.3 | 18.53, 19.91 | linear model, official RMSE at RUL 0-25 and 26-50 | `report/results/m4_official_test/by_rul_range.csv` |
| 7.3 | 59.5%, 64.6%, 50.3%, 54.6% | late share in cross-validation, RUL 26-50 and 51-75, stacking and LSTM | `report/results/m4_development/by_rul_range.csv` |
| A | 1.8.0 | scikit-learn version of the saved outputs of notebook 03 | `notebooks/03_features_ensembles.ipynb`, cell 1 |
| A | Python 3.14, seed 42 | final runs | `report/results/m4_official_test/run.json` |
| A | Python 3.13; folds created with 1.9.1 | first three notebooks; folds | Metadata of notebooks 01, 02 and 03 (language_info.version = 3.13.18); README_M1.md |
| 9 | 0.9 | gain of stacking over the tuned forest | Derived: 13.97-13.07 (Table 12); paired pooled difference -0.91 (Table 8) |
| Abstract | 2.08 [0.83, 3.43] | LSTM minus stacking, official RMSE, rounded | `notebooks/04_deep_learning.ipynb`, cell 15 |
| 9 | 3.7 | gain from the per-engine baseline, linear model | Derived: 21.72-18.07 (Table 4) |
| A | package versions | environment | `requirements.txt` |
| A | 2.12.1 | PyTorch | `requirements_m4.txt` |
