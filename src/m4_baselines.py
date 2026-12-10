"""Replay the frozen M1, M2 and M3 comparison models without rerunning searches."""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor, StackingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

from .preprocessing import fold_splits, make_pipeline

BASELINE_NAMES = ["linear", "m2_rf", "m3_stacking"]
META_COLUMNS = ["unit_id", "cycle", "RUL", "RUL_capped"]


def build_multiscale_features(raw, base, cfg):
    """Port F3 from notebook 03 cell 448115c6, reusing already-built M1 features."""
    sensors = list(cfg["selected_features"])
    if "s14" not in sensors:
        sensors.append("s14")
    # Match the historical notebook's configuration lookup and default of 20.
    baseline_k = int(cfg.get("baseline_k", 20))

    def causal_deviation(series):
        values = series.to_numpy(dtype=float)
        cumulative = np.cumsum(values)
        position = np.arange(len(values))
        counts = np.minimum(position + 1, baseline_k)
        sums = np.where(position < baseline_k, cumulative, cumulative[min(baseline_k, len(values)) - 1])
        return pd.Series(values - sums / counts, index=series.index)

    features = {}
    by_engine = raw.groupby("unit_id", group_keys=False)
    for sensor in sensors:
        dev = by_engine[sensor].apply(causal_deviation).groupby(raw["unit_id"])
        mean10 = dev.transform(lambda series: series.rolling(10, min_periods=1).mean())
        mean30 = dev.transform(lambda series: series.rolling(30, min_periods=1).mean())
        features[f"{sensor}_mean10"] = mean10
        features[f"{sensor}_mean30"] = mean30
        features[f"{sensor}_delta_10_30"] = mean10 - mean30
        features[f"{sensor}_std15"] = dev.transform(lambda series: series.rolling(15, min_periods=1).std().fillna(0))
    metadata = [column for column in META_COLUMNS if column in base]
    return pd.concat([base[metadata], pd.DataFrame(features, index=base.index)], axis=1)


def baseline_models(training, cfg):
    """Instantiate the exact saved M2 RF and M3 C/D stacking specifications."""
    seed = cfg["random_state"]
    inner_cv = [(tr, va) for tr, va in fold_splits(training, cfg) if len(va)]
    base_estimators = [
        ("hgb", HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=50,
            l2_regularization=1.0, early_stopping=False, random_state=seed)),
        ("rf", RandomForestRegressor(n_estimators=300, max_depth=12, min_samples_leaf=15,
                                     max_features="sqrt", random_state=seed, n_jobs=-1)),
        ("svr", SVR(kernel="rbf", C=10.0, epsilon=0.5, gamma="scale")),
        ("ridge", Ridge(alpha=500.0, random_state=seed)),
    ]
    return {
        "linear": make_pipeline(LinearRegression(), cfg),
        "m2_rf": make_pipeline(RandomForestRegressor(
            n_estimators=300, max_depth=10, min_samples_leaf=15, max_features="sqrt",
            random_state=seed, n_jobs=-1), cfg),
        "m3_stacking": StackingRegressor(
            estimators=[(name, Pipeline([("scaler", StandardScaler()), ("model", estimator)]))
                        for name, estimator in base_estimators],
            final_estimator=Ridge(alpha=10.0, positive=True, random_state=seed),
            cv=inner_cv, n_jobs=-1),
    }


def model_features(name, base, multi, cfg):
    """Keep inputs in the notebook's column order and exclude endpoint metadata."""
    if name == "m3_stacking":
        return multi.drop(columns=META_COLUMNS, errors="ignore")
    return base[cfg["feature_columns"]]


def fit_baselines(base, multi, cfg):
    models = baseline_models(base, cfg)
    for name, model in models.items():
        model.fit(model_features(name, base, multi, cfg), base["RUL_capped"])
    return models


def predict_baselines(models, base, multi, cfg):
    predictions = base[["unit_id", "cycle"]].copy()
    for name, model in models.items():
        predictions[name] = model.predict(model_features(name, base, multi, cfg))
    return predictions
