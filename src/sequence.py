"""Engine-level splits, scaling, and causal windows for Module 4."""

import re

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

KEYS = ["unit_id", "cycle"]
WINDOW = 20


def inner_split(frame, outer_splits, outer_fold):
    """Use the next frozen fold as inner validation, cycling back after fold 4."""
    outer_train = outer_splits[outer_fold][0]
    inner_validation = outer_splits[(outer_fold + 1) % len(outer_splits)][1]
    validation_ids = frame.iloc[inner_validation]["unit_id"].unique()
    inner_train = outer_train[~frame.iloc[outer_train]["unit_id"].isin(validation_ids).to_numpy()]
    return inner_train, inner_validation


def sensor_columns(feature_columns):
    """Accept only M1's trailing sensor features, never metadata or target columns."""
    columns = list(feature_columns)
    if not columns or any(re.fullmatch(r"s(?:[1-9]|1\d|2[01])_mean10", c) is None for c in columns):
        raise ValueError("Sequence inputs must be M1 sensor mean10 columns")
    return columns


def fit_scaler(frame, feature_columns, training_engine_ids):
    """Fit on original feature rows from the training engines, before padding."""
    columns = sensor_columns(feature_columns)
    train_rows = frame.loc[frame["unit_id"].isin(training_engine_ids), columns]
    return StandardScaler().fit(train_rows)


def build_sequences(frame, feature_columns, scaler, *, window=WINDOW, last_only=False):
    """Return float32 windows and aligned endpoint metadata, sorted by engine/cycle."""
    columns = sensor_columns(feature_columns)
    ordered = frame.sort_values(KEYS).reset_index(drop=True)
    engine_cycles = ordered.groupby("unit_id", sort=False)["cycle"]
    if not (engine_cycles.first() == 1).all() or not (engine_cycles.diff().dropna() == 1).all():
        raise ValueError("Cycles must start at 1 and be contiguous within each engine")
    values = scaler.transform(ordered[columns]).astype(np.float32)
    metadata = KEYS + [name for name in ("RUL", "RUL_capped") if name in ordered]
    offsets = np.arange(window - 1, -1, -1)
    windows, endpoints = [], []
    for positions in ordered.groupby("unit_id", sort=False).indices.values():
        end = np.arange(len(positions))
        if last_only:
            end = end[-1:]
        # Negative offsets are padded using the first available feature row.
        history = (end[:, None] - offsets).clip(min=0)
        windows.append(values[positions[history]])
        endpoints.append(ordered.iloc[positions[end]][metadata])
    return np.concatenate(windows), pd.concat(endpoints, ignore_index=True)
