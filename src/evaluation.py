"""Module 1 - metrics and the one-shot final evaluation.

This is the ONLY file of the project allowed to read ``test_*.txt`` and ``RUL_*.txt``,
and only inside ``evaluate_last_cycle``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .preprocessing import _resolve, build_features, load_config, load_data


def rmse(y_true, y_pred) -> float:
    """Root mean squared error, in cycles."""
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sqrt(np.mean(d ** 2)))


def nasa_score(y_true, y_pred) -> float:
    """PHM08 asymmetric score (lower is better), a SUM over predictions.

    With d = predicted - true: ``exp(-d/13) - 1`` if d < 0 (early), ``exp(d/10) - 1``
    otherwise (late). Late predictions cost more. Because it is a sum, compare it only
    on the same set of predictions; a few large errors can dominate it.
    """
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))


def error_by_rul_range(y_true, y_pred, bins=(0, 25, 50, 75, 100, 125, np.inf)) -> pd.DataFrame:
    """RMSE and bias per range of ``y_true``.

    Ranges, for the default bins (same as the notebook): 0-25, 26-50, 51-75, 76-100,
    101-124 and >= 125. In general: ``(a, b]`` intervals, the first one also containing
    its lower edge, except that the last finite edge opens the top range ``[edge, inf)``.
    That way rows sitting exactly at the cap (39% of the capped target) form their own range.

    Returns one row per range: ``n``, ``rmse``, ``bias`` (mean of pred - true; > 0 means
    late / optimistic) and ``pct_late`` (% of predictions above the truth).
    Pass the TRUE RUL as ``y_true`` to report honest errors; ranges with no row are kept (NaN).
    """
    t = np.asarray(y_true, dtype=float)
    d = np.asarray(y_pred, dtype=float) - t
    edges = list(bins)
    if len(edges) < 3 or not np.isinf(edges[-1]):
        raise ValueError("bins must have at least 3 edges and end with inf")
    top = edges[-2]
    fmt = lambda v: str(int(v)) if float(v).is_integer() else f"{v:g}"
    rows = {}
    for i in range(len(edges) - 2):
        lo, hi = edges[i], edges[i + 1]
        mask = (t >= lo if i == 0 else t > lo) & (t < hi if hi == top else t <= hi)
        is_int = float(lo).is_integer() and float(hi).is_integer()
        lo_lab = fmt(lo) if i == 0 else (fmt(lo + 1) if is_int else f">{fmt(lo)}")
        hi_lab = fmt(hi - 1) if (hi == top and is_int) else (f"<{fmt(hi)}" if hi == top else fmt(hi))
        rows[f"{lo_lab}-{hi_lab}"] = mask
    rows[f">={fmt(top)}"] = t >= top
    out = []
    for label, mask in rows.items():
        n = int(mask.sum())
        out.append({"rul_range": label, "n": n,
                    "rmse": float(np.sqrt(np.mean(d[mask] ** 2))) if n else np.nan,
                    "bias": float(d[mask].mean()) if n else np.nan,
                    "pct_late": float(100 * np.mean(d[mask] > 0)) if n else np.nan})
    return pd.DataFrame(out).set_index("rul_range")


def align_predictions(endpoints: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """Align predictions by engine and cycle, verify coverage, and clip at zero."""
    keys = ["unit_id", "cycle"]
    model_columns = [column for column in predictions if column not in keys]
    if not model_columns or len(endpoints) != len(predictions):
        raise ValueError("Prediction endpoints must match evaluation endpoints")
    aligned = endpoints.merge(predictions, on=keys, how="left", sort=False, validate="one_to_one")
    values = aligned[model_columns].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Each endpoint must have a finite prediction from every model")
    aligned[model_columns] = np.maximum(values, 0)
    return aligned


def evaluate_last_cycle(model=None, fd: str = "FD001", cfg: dict | None = None, *,
                        trajectory_predictor=None, expected_engines: int | None = None) -> dict | pd.DataFrame:
    """FINAL evaluation on the test set: one prediction per test engine, at its last cycle.

    WARNING - call this ONLY ONCE, for the final evaluation, after every choice
    (features, hyper-parameters, model) has been frozen with the training folds.
    NEVER use it for model selection or tuning: the test set would become a
    validation set and the reported score would be optimistic.

    Steps: load ``test_{fd}.txt``; build the causal features over each engine's whole
    (truncated) trajectory; keep the last cycle of each engine; predict; clip negative
    predictions to 0; compare with the TRUE (uncapped) RUL from ``RUL_{fd}.txt``
    (one value per engine, in ``unit_id`` order).

    Parameters
    ----------
    model : pipeline from ``make_pipeline`` already fitted on ALL training engines.
    fd : sub-dataset name.
    cfg : configuration dict (defaults to ``config.json``).
    trajectory_predictor : alternative to model. Takes the full unlabelled raw test
        trajectories and returns unit_id, cycle, and one prediction column per model.
    expected_engines : expected official engine count for the trajectory interface.

    Returns
    -------
    dict with ``rmse`` and ``nasa_score`` against the true RUL, plus ``n_engines``,
    ``bias``, ``pct_late``, ``by_rul_range`` (DataFrame), ``shortest_trajectory``
    (cycles; compare with window / baseline_k) and ``predictions`` (DataFrame).
    With trajectory_predictor, returns the aligned endpoint table with true RUL
    and clipped model predictions. The same label read serves all predictors.
    """
    cfg = load_config() if cfg is None else cfg
    test = load_data(fd, split="test", cfg=cfg, final_evaluation=True)
    if trajectory_predictor is None:
        feats = build_features(test, cfg)
        last = feats.groupby("unit_id", sort=True).tail(1).sort_values("unit_id")
    else:
        last = (
            test.groupby("unit_id", as_index=False, sort=True)["cycle"].max()
            .loc[:, ["unit_id", "cycle"]]
        )
        engine_count = len(last) if expected_engines is None else expected_engines
        if not np.array_equal(last["unit_id"].to_numpy(), np.arange(1, engine_count + 1)):
            raise ValueError("Official engine IDs must be consecutive from 1 to the expected count")
        aligned = align_predictions(last, trajectory_predictor(test))

    rul_path = _resolve(cfg["paths"]["data_dir"]) / f"RUL_{fd}.txt"
    labels = pd.read_csv(rul_path, sep=r"\s+", header=None)
    y_true = labels.iloc[:, 0].to_numpy(dtype=float)
    if len(y_true) != len(last):
        raise ValueError(f"{rul_path.name} has {len(y_true)} values for {len(last)} test engines")

    if trajectory_predictor is not None:
        if labels.shape[1] != 1 or not np.isfinite(y_true).all() or (y_true < 0).any():
            raise ValueError("Expected one finite, nonnegative RUL label per engine")
        aligned.insert(2, "RUL", y_true)
        return aligned

    y_pred = np.clip(np.asarray(model.predict(last[cfg["feature_columns"]]), dtype=float), 0, None)
    d = y_pred - y_true
    return {
        "rmse": rmse(y_true, y_pred),
        "nasa_score": nasa_score(y_true, y_pred),
        "n_engines": int(len(d)),
        "bias": float(d.mean()),
        "pct_late": float(100 * np.mean(d > 0)),
        "by_rul_range": error_by_rul_range(y_true, y_pred),
        "shortest_trajectory": int(test.groupby("unit_id")["cycle"].max().min()),
        "predictions": pd.DataFrame({"unit_id": last["unit_id"].to_numpy(), "last_cycle": last["cycle"].to_numpy(),
                                     "rul_true": y_true, "rul_pred": y_pred}),
    }
