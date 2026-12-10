"""Module 1 - data loading, target, causal per-engine features, pipeline and folds.

All decisions (selected sensors, window, baseline, cap, folds) come from
``config.json`` and were validated in ``notebooks/01_eda_preprocessing.ipynb``.

Leakage rules encoded here
--------------------------
* ``build_features`` only uses, for each row, the same engine's current and past
  cycles. It learns nothing across engines, so it is safe to apply before splitting.
* Everything that learns statistics across engines (the scaler, the model) lives in
  ``make_pipeline`` and must be fitted on training folds only.
* Splits are by engine, read from ``data/folds.csv`` (``fold_splits``).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config.json"


def load_config(path: str | Path | None = None) -> dict:
    """Read ``config.json`` (project root by default) and return it as a dict."""
    with open(Path(path) if path is not None else CONFIG_PATH, encoding="utf-8") as fh:
        return json.load(fh)


def _resolve(relative: str | Path) -> Path:
    """Turn a path from the config (relative to the project root) into a usable path."""
    p = Path(relative)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_data(fd: str = "FD001", split: str = "train", cfg: dict | None = None, *,
              final_evaluation: bool = False) -> pd.DataFrame:
    """Load one C-MAPSS file with named columns.

    Reads ``<data_dir>/{split}_{fd}.txt`` (space separated, no header, 26 columns).

    Parameters
    ----------
    fd : sub-dataset name, e.g. ``"FD001"``.
    split : ``"train"`` or ``"test"``. Other modules must only use ``"train"``.
    cfg : configuration dict (defaults to ``config.json``).
    final_evaluation : safety lock. The test split is refused unless this is True.
        Only ``evaluation.evaluate_last_cycle`` sets it; do not set it anywhere else.
    """
    cfg = load_config() if cfg is None else cfg
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    if split == "test" and not final_evaluation:
        raise PermissionError("the test split is reserved for evaluation.evaluate_last_cycle() "
                              "(final evaluation only, never for model selection)")
    path = _resolve(cfg["paths"]["data_dir"]) / f"{split}_{fd}.txt"
    # Lines end with trailing spaces: split on any whitespace, not on a single space.
    df = pd.read_csv(path, sep=r"\s+", header=None, names=cfg["raw_columns"])
    if df.shape[1] != 26:
        raise ValueError(f"expected 26 columns in {path.name}, got {df.shape[1]}")
    return df


def add_rul(df: pd.DataFrame, cap: int | None = 125) -> pd.DataFrame:
    """Add the target columns to a TRAINING frame (run-to-failure engines only).

    ``RUL`` = (last cycle of the engine) - cycle, uncapped, 0 at failure.
    ``RUL_capped`` = min(RUL, cap). With ``cap=None`` only ``RUL`` is added.
    The uncapped column is always kept. Do not call this on the test split:
    test engines are cut before failure, their true RUL is in the RUL file.
    """
    out = df.copy()
    out["RUL"] = out.groupby("unit_id")["cycle"].transform("max") - out["cycle"]
    if cap is not None:
        out["RUL_capped"] = out["RUL"].clip(upper=cap)
    return out


def feature_names(cfg: dict) -> list[str]:
    """Names of the columns produced by ``build_features`` for this configuration."""
    window = int(cfg["feature_step"]["window"])
    suffix = "raw" if window == 1 else f"mean{window}"
    return [f"{s}_{suffix}" for s in cfg["selected_features"]]


def build_features(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Causal per-engine features. Learns nothing across engines.

    For each selected sensor, with ``window`` and ``baseline_k`` from
    ``cfg["feature_step"]``:

    1. Baseline deviation (if ``baseline_k`` is not null): subtract the mean of the
       engine's FIRST ``baseline_k`` cycles. For a row before cycle ``baseline_k``,
       and for an engine shorter than ``baseline_k`` cycles, the mean of the cycles
       seen so far (1..t) is used instead, so no future cycle is ever used.
    2. Trailing rolling mean over ``window`` cycles (current and past cycles of the
       same engine, ``min_periods=1``: early rows use a shorter window, no row is lost).

    With the validated settings (window=10, baseline_k=20) the feature ``s9_mean10``
    is "trailing 10-cycle mean of (s9 - mean of the engine's first 20 cycles)".

    Parameters
    ----------
    df : frame with ``unit_id``, ``cycle`` and the selected sensors; rows sorted by
        cycle within each engine, cycles contiguous, each engine starting at cycle 1.
    cfg : configuration dict (defaults to ``config.json``).

    Returns
    -------
    DataFrame with the same index and row order: ``unit_id``, ``cycle``, the target
    columns if present (``RUL``, ``RUL_capped``), then the feature columns
    (``cfg["feature_columns"]``). Values are NOT scaled.
    """
    cfg = load_config() if cfg is None else cfg
    sensors = list(cfg["selected_features"])
    window = int(cfg["feature_step"]["window"])
    baseline_k = cfg["feature_step"]["baseline_k"]

    missing = [c for c in ["unit_id", "cycle", *sensors] if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if not df.index.is_unique:
        raise ValueError("the index must be unique (use reset_index(drop=True))")
    if df[sensors].isna().any().any():
        raise ValueError("missing values found; no imputer is defined (train has none)")
    by_unit = df.groupby("unit_id", sort=False)
    if not (by_unit["cycle"].diff().dropna() == 1).all():
        raise ValueError("cycles must be sorted and contiguous within each unit_id")
    if baseline_k is not None and not (by_unit["cycle"].first() == 1).all():
        raise ValueError("each engine must start at cycle 1: the baseline is defined on its first cycles")

    vals = df[sensors].astype(float)
    if baseline_k is not None:
        rank = by_unit.cumcount()  # 0, 1, 2, ... within each engine
        # Mean of the cycles seen so far, frozen once baseline_k cycles are available.
        expanding = vals.groupby(df["unit_id"], sort=False).expanding().mean().reset_index(level=0, drop=True)
        base = expanding.loc[df.index].copy()
        base[(rank >= int(baseline_k)).to_numpy()] = np.nan
        base = base.groupby(df["unit_id"], sort=False).ffill()
        vals = vals - base

    if window > 1:
        # Trailing window: no center=True, so only the current and past cycles are used.
        vals = (vals.groupby(df["unit_id"], sort=False).rolling(window, min_periods=1).mean()
                .reset_index(level=0, drop=True).loc[df.index])

    names = feature_names(cfg)
    if "feature_columns" in cfg and list(cfg["feature_columns"]) != names:
        raise ValueError("config.json is inconsistent: 'feature_columns' does not match "
                         f"'selected_features' / 'feature_step' (expected {names})")
    vals.columns = names
    keep = ["unit_id", "cycle"] + [c for c in ("RUL", "RUL_capped") if c in df.columns]
    return pd.concat([df[keep], vals], axis=1)


def make_pipeline(model, cfg: dict | None = None) -> Pipeline:
    """Return an UNFITTED ``Pipeline``: ``StandardScaler`` (if ``cfg["scale"]``) then ``model``.

    Every step that learns statistics across engines belongs here, so that it is
    fitted on the training folds only. Fit it on ``X = features[cfg["feature_columns"]]``.
    To add a learned step (PCA, feature selection, ...), insert it in the returned
    pipeline, never before the split. Sample weights go to ``fit`` as
    ``model__sample_weight`` and must be computed from training-fold targets.
    """
    cfg = load_config() if cfg is None else cfg
    steps = [("scale", StandardScaler())] if cfg.get("scale", True) else []
    steps.append(("model", model))
    return Pipeline(steps)


def make_folds(df: pd.DataFrame, cfg: dict | None = None) -> pd.DataFrame:
    """Compute the engine-level folds (``unit_id``, ``fold``) with ``GroupKFold``.

    Used ONCE to create ``data/folds.csv`` (with scikit-learn 1.9.1). Other modules
    must read that file (``load_folds`` / ``fold_splits``) instead of calling this
    function: ``GroupKFold`` does NOT assign the same folds in every scikit-learn
    version (30 of 100 engines differ between 1.5.2 and 1.9.1), so regenerating the
    folds would make results impossible to compare.
    """
    cfg = load_config() if cfg is None else cfg
    fold = np.full(len(df), -1)
    splitter = GroupKFold(n_splits=int(cfg["cv"]["n_splits"]))  # deterministic: no shuffling
    for k, (_, val_idx) in enumerate(splitter.split(df, groups=df[cfg["cv"]["groups"]])):
        fold[val_idx] = k
    out = pd.DataFrame({"unit_id": df["unit_id"].to_numpy(), "fold": fold}).drop_duplicates()
    return out.sort_values("unit_id").reset_index(drop=True)


def load_folds(cfg: dict | None = None) -> pd.DataFrame:
    """Read ``data/folds.csv``: one row per training engine, columns ``unit_id`` and ``fold`` (0-4)."""
    cfg = load_config() if cfg is None else cfg
    return pd.read_csv(_resolve(cfg["paths"]["folds"]))


def fold_splits(df: pd.DataFrame, cfg: dict | None = None) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the 5 ``(train_idx, val_idx)`` pairs (row positions in ``df``) from ``data/folds.csv``.

    Fold ``k`` validates on the engines with ``fold == k`` and trains on all the others.
    The list can be passed as ``cv=`` to scikit-learn tools (``cross_val_predict``,
    ``GridSearchCV``), provided ``X`` has the same row order as ``df``.
    """
    folds = load_folds(cfg).set_index("unit_id")["fold"]
    unknown = set(df["unit_id"].unique()) - set(folds.index)
    if unknown:
        raise ValueError(f"engines without a fold in folds.csv: {sorted(unknown)}")
    row_fold = df["unit_id"].map(folds).to_numpy()
    return [(np.flatnonzero(row_fold != k), np.flatnonzero(row_fold == k)) for k in sorted(folds.unique())]
