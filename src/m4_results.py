"""Metrics, engine-bootstrap intervals, and reusable report outputs for M4."""

import numpy as np
import pandas as pd

from .evaluation import error_by_rul_range, nasa_score, rmse


def targets(table):
    names = {"true": "RUL"}
    if "RUL_capped" in table:
        names["capped"] = "RUL_capped"
    return names


def score_predictions(table, models):
    """Score one aligned table. Positive signed error means predicted failure is late."""
    rows = []
    for model in models:
        prediction = table[model].to_numpy(dtype=float)
        true = table["RUL"].to_numpy(dtype=float)
        score = nasa_score(true, prediction)
        row = {"model": model, "n_engines": table["unit_id"].nunique(), "n_endpoints": len(table),
               "nasa_score": score, "nasa_per_endpoint": score / len(table),
               "pct_late": 100 * np.mean(prediction > true)}
        for label, column in targets(table).items():
            target = table[column].to_numpy(dtype=float)
            error = prediction - target
            row[f"rmse_{label}"] = rmse(target, prediction)
            row[f"mae_{label}"] = np.mean(np.abs(error))
            row[f"bias_{label}"] = np.mean(error)
        rows.append(row)
    return pd.DataFrame(rows)


def bootstrap_intervals(table, models, *, repeats=2000, seed=42):
    """Resample whole engines using the same draws across all fitted models."""
    group = table["unit_id"]
    counts = group.value_counts().sort_index()
    rng = np.random.default_rng(seed)
    draw = rng.integers(len(counts), size=(repeats, len(counts)))
    sizes = counts.to_numpy()[draw].sum(axis=1)
    distributions = {}
    for model in models:
        signed = table[model] - table["RUL"]
        contributions = {
            "nasa_score": np.expm1(np.where(signed < 0, -signed / 13., signed / 10.)),
        }
        for label, column in targets(table).items():
            error = table[model] - table[column]
            contributions[f"rmse_{label}"] = error ** 2
            contributions[f"mae_{label}"] = error.abs()
            contributions[f"bias_{label}"] = error
        by_engine = pd.DataFrame(contributions).groupby(group, sort=True).sum()
        estimates = by_engine.sum().to_numpy(dtype=float)
        samples = by_engine.to_numpy(dtype=float)[draw].sum(axis=1)
        for i, metric in enumerate(by_engine.columns):
            estimate, values = estimates[i], samples[:, i]
            if metric != "nasa_score":
                estimate, values = estimate / len(table), values / sizes
            if metric.startswith("rmse_"):
                estimate, values = np.sqrt(estimate), np.sqrt(values)
            distributions[model, metric] = (estimate, values)

    def interval(model, metric, estimate, values, reference=""):
        low, high = np.percentile(values, [2.5, 97.5])
        return {"model": model, "reference": reference, "metric": metric,
                "estimate": estimate, "ci_low": low, "ci_high": high}

    rows = [interval(model, metric, estimate, values)
            for (model, metric), (estimate, values) in distributions.items()]
    for (model, metric), (estimate, values) in distributions.items():
        if model == "lstm":
            for reference in (name for name in models if name != model):
                other, other_values = distributions[reference, metric]
                rows.append(interval(model, metric, estimate - other, values - other_values, reference))
    return pd.DataFrame(rows)


def save_results(table, models, directory):
    """Persist aligned predictions, signed residuals, score tables, and uncertainty."""
    directory.mkdir(parents=True, exist_ok=True)
    table.to_csv(directory / "predictions.csv", index=False)
    residuals = table[["unit_id", "cycle", "RUL"]].copy()
    ranges = []
    for model in models:
        residuals[model] = table[model] - table["RUL"]
        ranges.append(error_by_rul_range(table["RUL"], table[model]).assign(model=model))
    residuals.to_csv(directory / "signed_errors.csv", index=False)
    pd.concat(ranges).to_csv(directory / "by_rul_range.csv")
    scores = score_predictions(table, models)
    scores.to_csv(directory / "metrics.csv", index=False)
    bootstrap_intervals(table, models).to_csv(directory / "bootstrap_95ci.csv", index=False)
    return scores


def save_figures(table, models, directory, *, history=None, prefix="m4"):
    """Plot report figures from saved predictions and, when available, learning curves."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory.mkdir(parents=True, exist_ok=True)

    def save(figure, name):
        figure.tight_layout()
        figure.savefig(directory / f"{prefix}_{name}.png", dpi=160)
        plt.close(figure)

    scores = score_predictions(table, models).set_index("model")
    metrics = ["rmse_capped", "rmse_true"] if "rmse_capped" in scores else ["rmse_true"]
    axes = scores[metrics].rename(columns={"rmse_capped": "Capped target", "rmse_true": "True RUL"}).plot.bar(
        rot=0, ylabel="RMSE (cycles)", xlabel="", figsize=(7, 3.8))
    save(axes.figure, "model_comparison")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    signed_errors = table[models].to_numpy() - table["RUL"].to_numpy()[:, None]
    histogram_bins = np.histogram_bin_edges(signed_errors.ravel(), bins=35)
    for model in models:
        error = table[model] - table["RUL"]
        axes[0].hist(error, bins=histogram_bins, histtype="step", label=model)
        by_range = error_by_rul_range(table["RUL"], table[model])
        axes[1].plot(by_range.index, by_range["bias"], marker="o", label=model)
    axes[0].set(xlabel="Prediction minus true RUL (cycles)", ylabel="Endpoints")
    axes[1].axhline(0, color="grey", linewidth=1)
    axes[1].set(xlabel="True RUL range (cycles)", ylabel="Mean signed error (cycles)")
    axes[1].tick_params(axis="x", labelrotation=25)
    axes[0].legend()
    save(fig, "residuals")

    if history is not None:
        folds = list(history.groupby("outer_fold", sort=True))
        fig, axes = plt.subplots(1, len(folds), figsize=(3 * len(folds), 3.6), squeeze=False, sharey=True)
        for ax, (fold, curve) in zip(axes[0], folds):
            ax.plot(curve["epoch"], curve["train_rmse_capped"], label="Train")
            ax.plot(curve["epoch"], curve["validation_rmse_capped"], label="Inner validation")
            ax.axvline(curve["selected_epoch"].iloc[0], color="grey", linestyle="--")
            ax.set(title=f"Outer fold {fold}", xlabel="Epoch")
        axes[0, 0].set_ylabel("Capped RMSE (cycles)")
        axes[0, 0].legend()
        save(fig, "learning_curves")

        engines = np.sort(table["unit_id"].unique())
        chosen = np.unique(engines[[0, len(engines) // 2, -1]])
        fig, axes = plt.subplots(1, len(chosen), figsize=(4 * len(chosen), 4), squeeze=False, sharey=True)
        for ax, engine in zip(axes[0], chosen):
            track = table.loc[table["unit_id"] == engine].sort_values("cycle")
            ax.plot(track["cycle"], track["RUL"], color="black", label="True RUL")
            ax.plot(track["cycle"], track["RUL_capped"], color="grey", linestyle="--", label="Capped RUL")
            for model in models:
                ax.plot(track["cycle"], track[model], label=model)
            ax.set(title=f"Engine {engine}", xlabel="Cycle")
        axes[0, 0].set_ylabel("RUL (cycles)")
        axes[0, 0].legend()
        save(fig, "oof_trajectories")
