"""Effect of clipping negative predictions at zero, and two related checks.

Explains why the linear baseline scores 18.07 cycles in notebooks 01-03 and 17.00
cycles in Module 4: same data, folds, features and model, but src/evaluation.py
(align_predictions) applies max(prediction, 0) before scoring.

Inputs: data/raw/CMAPSSData/train_FD001.txt, data/folds.csv, config.json and the
saved predictions under report/results/. It never opens test_FD001.txt or
RUL_FD001.txt, fits only the linear baseline on training engines, and changes no
existing file. Output: the console and report/results/clipping_check.csv.

Run from the repository root:  python -B -m report.clipping_check
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.evaluation import rmse
from src.preprocessing import (add_rul, build_features, fold_splits, load_config,
                               load_data, make_pipeline)

RESULTS = Path(__file__).resolve().parent / "results"
MODELS = ["linear", "m2_rf", "m3_stacking", "lstm"]


def main():
    rows = []

    def add(check, model, variant, value):
        rows.append({"check": check, "model": model, "variant": variant, "value": float(value)})

    # 1. Refit the linear baseline on the frozen engine folds (training engines only).
    cfg = load_config()
    df = build_features(add_rul(load_data("FD001", "train"), cap=cfg["rul_cap"]), cfg)
    x, y, rul = df[cfg["feature_columns"]], df["RUL_capped"].to_numpy(), df["RUL"].to_numpy()
    splits = list(fold_splits(df, cfg))
    raw = np.empty(len(df))
    for train, valid in splits:
        model = make_pipeline(LinearRegression(), cfg).fit(x.iloc[train], y[train])
        raw[valid] = model.predict(x.iloc[valid])
    near = rul <= 30
    for variant, pred in [("unclipped", raw), ("clipped", np.maximum(raw, 0))]:
        folds = [rmse(y[valid], pred[valid]) for _, valid in splits]
        add("capped RMSE, mean of 5 folds", "linear", variant, np.mean(folds))
        add("capped RMSE, sample SD of 5 folds", "linear", variant, np.std(folds, ddof=1))
        add("capped RMSE, pooled", "linear", variant, rmse(y, pred))
        add("RMSE on true RUL <= 30", "linear", variant, rmse(rul[near], pred[near]))
    negative = raw < 0
    add("% of predictions below zero", "linear", "unclipped", 100 * negative.mean())
    add("% of negative predictions with true RUL <= 30", "linear", "unclipped",
        100 * (rul[negative] <= 30).mean())

    # 2. The clipped refit must equal the predictions saved by Module 4.
    saved = pd.read_csv(RESULTS / "m4_development" / "predictions.csv")
    merged = df[["unit_id", "cycle"]].assign(refit=np.maximum(raw, 0)).merge(
        saved, on=["unit_id", "cycle"], validate="one_to_one")
    gap = np.abs(merged["refit"] - merged["linear"]).max()
    assert len(merged) == len(df) and gap < 1e-6, gap
    add("max |refit - saved Module 4 prediction|", "linear", "clipped", gap)

    # 3. Saved out-of-fold predictions: error near failure, and can a model exceed the cap?
    near = saved["RUL"] <= 30
    for name in MODELS:
        add("RMSE on true RUL <= 30 (saved predictions)", name, "clipped",
            rmse(saved.loc[near, "RUL"], saved.loc[near, name]))
        add("largest out-of-fold prediction", name, "clipped", saved[name].max())

    # 4. Shortest official test trajectory, read from the saved predictions.
    official = pd.read_csv(RESULTS / "m4_official_test" / "predictions.csv")
    add("shortest official test trajectory (cycles)", "all", "-", official["cycle"].min())

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "clipping_check.csv", index=False)
    print(table.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
