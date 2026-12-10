"""Reproduce the FD001 development experiment or the separate locked evaluation."""

import argparse
import hashlib
import json
import platform
from importlib.metadata import version

import numpy as np
import pandas as pd

from . import deep_learning as dl
from .evaluation import align_predictions, evaluate_last_cycle
from .m4_baselines import BASELINE_NAMES, build_multiscale_features, fit_baselines, predict_baselines
from .m4_results import save_figures, save_results, score_predictions
from .preprocessing import PROJECT_ROOT, _resolve, add_rul, build_features, fold_splits, load_config, load_data
from .sequence import KEYS, WINDOW, build_sequences, fit_scaler, inner_split

RESULTS = PROJECT_ROOT / "report" / "results"
FIGURES = PROJECT_ROOT / "report" / "figures"
MODELS = [*BASELINE_NAMES, "lstm"]


def load_training(cfg):
    """Load complete run-to-failure training histories and attach the two targets."""
    if cfg["dataset"] != "FD001" or cfg["rul_cap"] != dl.TARGET_SCALE or len(cfg["feature_columns"]) != 13:
        raise ValueError("M4 requires FD001 with the frozen 13 features and cap 125")
    raw = load_data("FD001", "train", cfg)
    if raw["unit_id"].nunique() != 100 or len(raw) != 20631:
        raise ValueError("Expected 100 full training engines and 20,631 rows")
    return add_rul(raw, cfg["rul_cap"])


def lstm_fold(base, splits, fold, cfg, max_epochs=dl.MAX_EPOCHS):
    """Choose an epoch on inner engines, refit from scratch, and predict outer engines."""
    features = cfg["feature_columns"]
    outer_train, outer_val = splits[fold]
    inner_train, inner_val = inner_split(base, splits, fold)
    sets = [set(base.iloc[indices]["unit_id"]) for indices in (inner_train, inner_val, outer_val)]
    if any(sets[i] & sets[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError("Inner-training, inner-validation, and outer-validation engines must be disjoint")

    inner_scaler = fit_scaler(base, features, list(sets[0]))
    x_train, train_keys = build_sequences(base.iloc[inner_train], features, inner_scaler)
    x_val, val_keys = build_sequences(base.iloc[inner_val], features, inner_scaler)
    _, epoch, history = dl.train_lstm(
        x_train, train_keys["RUL_capped"].to_numpy(),
        validation=(x_val, val_keys["RUL_capped"].to_numpy()), max_epochs=max_epochs)

    outer_scaler = fit_scaler(base, features, base.iloc[outer_train]["unit_id"].unique())
    x_refit, refit_keys = build_sequences(base.iloc[outer_train], features, outer_scaler)
    model, _, _ = dl.train_lstm(x_refit, refit_keys["RUL_capped"].to_numpy(), max_epochs=epoch)
    x_outer, outer_keys = build_sequences(base.iloc[outer_val], features, outer_scaler)
    predictions = outer_keys[KEYS].assign(lstm=dl.predict(model, x_outer))
    return predictions, pd.DataFrame(history).assign(outer_fold=fold, selected_epoch=epoch)


def protocol_manifest(cfg):
    """Record the inputs, software and protocol that must match before the final run."""
    source_files = ("run_m4.py", "sequence.py", "deep_learning.py", "m4_baselines.py",
                    "m4_results.py", "preprocessing.py", "evaluation.py")
    files = [PROJECT_ROOT / "config.json", _resolve(cfg["paths"]["folds"]),
             _resolve(cfg["paths"]["data_dir"]) / "train_FD001.txt",
             *(PROJECT_ROOT / "src" / name for name in source_files)]
    packages = ("numpy", "pandas", "scikit-learn", "scipy", "matplotlib", "torch")
    return {
        "sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files},
        "python": platform.python_version(),
        "packages": {name: version(name) for name in packages},
        "models": MODELS,
        "lstm": {"window": WINDOW, "hidden_units": dl.HIDDEN_UNITS, "batch_size": dl.BATCH_SIZE,
                 "learning_rate": dl.LEARNING_RATE, "max_epochs": dl.MAX_EPOCHS, "patience": dl.PATIENCE,
                 "seed": dl.SEED, "target_scale": dl.TARGET_SCALE},
    }


def run_development():
    """Run all five approved outer folds and save predictions, curves and summaries."""
    cfg = load_config()
    directory = RESULTS / "m4_development"
    directory.mkdir(parents=True, exist_ok=False)
    raw = load_training(cfg)
    base = build_features(raw, cfg)
    multi = build_multiscale_features(raw, base, cfg)
    splits = fold_splits(base, cfg)
    protocol = protocol_manifest(cfg)
    tables, histories, scores = [], [], []
    for fold, (train, validation) in enumerate(splits):
        print(f"Development fold {fold + 1}/{len(splits)}", flush=True)
        sequence_predictions, history = lstm_fold(base, splits, fold, cfg)
        models = fit_baselines(base.iloc[train], multi.iloc[train], cfg)
        predictions = predict_baselines(models, base.iloc[validation], multi.iloc[validation], cfg)
        predictions = align_predictions(predictions, sequence_predictions)
        endpoints = base.iloc[validation][KEYS + ["RUL", "RUL_capped"]]
        aligned = align_predictions(endpoints, predictions).assign(outer_fold=fold)
        tables.append(aligned)
        histories.append(history)
        scores.append(score_predictions(aligned, MODELS).assign(outer_fold=fold))
        aligned.to_csv(directory / f"outer_fold_{fold}_predictions.csv", index=False)
        history.to_csv(directory / f"inner_fold_{fold}_learning_curve.csv", index=False)

    oof = pd.concat(tables, ignore_index=True).sort_values(KEYS)
    if len(oof) != len(base) or oof.duplicated(KEYS).any():
        raise ValueError("Every training cycle must be scored exactly once")
    history = pd.concat(histories, ignore_index=True)
    fold_scores = pd.concat(scores, ignore_index=True)
    fold_scores.to_csv(directory / "outer_fold_metrics.csv", index=False)
    history.to_csv(directory / "inner_learning_curves.csv", index=False)
    pooled = save_results(oof, MODELS, directory).set_index("model")
    rmse_columns = ["rmse_capped", "rmse_true"]
    fold_groups = fold_scores.groupby("model")[rmse_columns]
    pd.concat([fold_groups.mean().add_prefix("mean_fold_"),
               fold_groups.std(ddof=1).add_prefix("sample_sd_fold_"),
               pooled[rmse_columns].add_prefix("pooled_oof_")], axis=1).to_csv(directory / "rmse_summary.csv")
    save_figures(oof, MODELS, FIGURES, history=history, prefix="m4_development")
    epochs = history.groupby("outer_fold")["selected_epoch"].first().tolist()
    manifest = {"protocol": protocol, "inner_selected_epochs": epochs, "final_epoch": int(np.median(epochs))}
    (directory / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved development results to {directory.relative_to(PROJECT_ROOT)}")


def run_smoke():
    """Check the real development path on six engines and two total LSTM epochs."""
    cfg = load_config()
    raw = load_training(cfg)
    splits = fold_splits(raw, cfg)
    inner_train, inner_val = inner_split(raw, splits, 0)
    ids = [u for indices in (inner_train, inner_val, splits[0][1])
           for u in sorted(raw.iloc[indices]["unit_id"].unique())[:2]]
    sample = raw.loc[raw["unit_id"].isin(ids) & (raw["cycle"] <= 32)]
    base = build_features(sample, cfg)
    splits = fold_splits(base, cfg)
    prediction, history = lstm_fold(base, splits, 0, cfg, max_epochs=1)
    endpoints = base.iloc[splits[0][1]][KEYS + ["RUL", "RUL_capped"]]
    table = align_predictions(endpoints, prediction).assign(outer_fold=0)
    directory = RESULTS / "m4_smoke"
    scores = save_results(table, ["lstm"], directory)
    history.to_csv(directory / "inner_learning_curves.csv", index=False)
    save_figures(table, ["lstm"], directory / "figures", history=history, prefix="m4_smoke")
    print(f"Smoke only: {len(ids)} development engines, two total LSTM epochs, "
          f"{len(table)} aligned outer predictions, finite RMSE={scores['rmse_capped'].iloc[0]:.3f}.")


def run_final():
    """Refit frozen models and report the single official last-observation comparison."""
    cfg = load_config()
    directory = RESULTS / "m4_official_test"
    if directory.exists():
        raise FileExistsError("An official evaluation was already started in this checkout")
    manifest_path = RESULTS / "m4_development" / "run.json"
    if not manifest_path.is_file():
        raise ValueError("A completed development run is required before official evaluation")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    epochs = manifest["inner_selected_epochs"]
    if (manifest["protocol"] != protocol_manifest(cfg) or len(epochs) != 5
            or any(not isinstance(epoch, int) or not 1 <= epoch <= dl.MAX_EPOCHS for epoch in epochs)
            or manifest["final_epoch"] != int(np.median(epochs))):
        raise ValueError("The official run must match the completed development protocol and median epoch")

    raw = load_training(cfg)
    base = build_features(raw, cfg)
    multi = build_multiscale_features(raw, base, cfg)
    models = fit_baselines(base, multi, cfg)
    features = cfg["feature_columns"]
    scaler = fit_scaler(base, features, base["unit_id"].unique())
    windows, keys = build_sequences(base, features, scaler)
    lstm, _, _ = dl.train_lstm(windows, keys["RUL_capped"].to_numpy(), max_epochs=manifest["final_epoch"])

    def predict_trajectories(history):
        test_base = build_features(history, cfg)
        test_multi = build_multiscale_features(history, test_base, cfg)
        last = test_base.groupby("unit_id", sort=True).tail(1).sort_values("unit_id")
        tabular = predict_baselines(models, last, test_multi.loc[last.index], cfg)
        x_last, last_keys = build_sequences(test_base, features, scaler, last_only=True)
        temporal = last_keys[KEYS].assign(lstm=dl.predict(lstm, x_last))
        return align_predictions(tabular, temporal)

    directory.mkdir(parents=True, exist_ok=False)
    official = evaluate_last_cycle(cfg=cfg, trajectory_predictor=predict_trajectories, expected_engines=100)
    save_results(official, MODELS, directory)
    save_figures(official, MODELS, FIGURES, prefix="m4_official_test")
    (directory / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Saved official results to {directory.relative_to(PROJECT_ROOT)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    subcommands.add_parser("smoke", help="small development-only test")
    subcommands.add_parser("development", help="full frozen five-fold experiment")
    final = subcommands.add_parser("final", help="one-time official evaluation after review")
    final.add_argument("--confirm-reviewed-development", action="store_true", required=True)
    args = parser.parse_args()
    {"smoke": run_smoke, "development": run_development, "final": run_final}[args.command]()


if __name__ == "__main__":
    main()
