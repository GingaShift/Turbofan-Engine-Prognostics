"""Verify saved M4 artifacts and export publication figures without fitting models."""

import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

REPORT = Path(__file__).resolve().parent
ROOT = REPORT.parent
RESULTS = REPORT / "results"
FIGURES = REPORT / "figures"
MODELS = ["linear", "m2_rf", "m3_stacking", "lstm"]
LABELS = dict(zip(MODELS, ["Linear regression", "Random forest", "Stacking", "LSTM"]))
COLORS = dict(zip(MODELS, ["#66676B", "#0072B2", "#008264", "#C94C13"]))
KEYS = ["unit_id", "cycle"]
RANGES = ["0-25", "26-50", "51-75", "76-100", "101-124", ">=125"]


def load_run(name):
    """Load a completed run's saved tables and manifest."""
    directory = RESULTS / f"m4_{name}"
    tables = ["predictions", "metrics", "bootstrap_95ci", "by_rul_range", "signed_errors"]
    if name == "development":
        tables += ["inner_learning_curves", "outer_fold_metrics", "rmse_summary"]
    data = {table: pd.read_csv(directory / f"{table}.csv") for table in tables}
    data["manifest"] = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    return data


def signed_errors(predictions):
    return predictions[MODELS].sub(predictions["RUL"], axis=0)


def nasa_penalty(errors):
    """The additive PHM08 score weights late errors with denominator 10."""
    return np.expm1(errors.where(errors.ge(0), -errors).div(10 + 3 * errors.lt(0)))


def positive_error_summary(predictions):
    """Measure frequency across all endpoints and severity among late predictions."""
    errors = signed_errors(predictions)
    rows = []
    for model in MODELS:
        late = errors.loc[errors[model] > 0, model]
        penalty = nasa_penalty(errors[model])
        rows.append({"model": model, "late_count": len(late), "late_pct": 100 * len(late) / len(errors),
                     "late_median": late.median(), "late_mean": late.mean(), "late_p90": late.quantile(.9),
                     "late_max": late.max(), "nasa_from_late": penalty.loc[late.index].sum(),
                     "late_nasa_share_pct": 100 * penalty.loc[late.index].sum() / penalty.sum()})
    return pd.DataFrame(rows).set_index("model")


def nasa_by_cap(predictions):
    """Decompose the uncapped NASA score on either side of the training cap."""
    high = predictions["RUL"].ge(125)
    penalty = nasa_penalty(signed_errors(predictions))
    high_score = penalty.loc[high].sum()
    low_score = penalty.loc[~high].sum()
    return pd.DataFrame({"n_ge_125": int(high.sum()), "n_lt_125": int((~high).sum()),
                         "score_ge_125": high_score, "share_ge_125_pct": 100 * high_score / penalty.sum(),
                         "score_lt_125": low_score, "score_per_endpoint_lt_125": low_score / (~high).sum()})


def trajectory_engines(predictions):
    """Pick the nearest 25th, 50th and 75th ranks of per-engine capped LSTM RMSE."""
    squared = (predictions["lstm"] - predictions["RUL_capped"]) ** 2
    rank = np.sqrt(squared.groupby(predictions["unit_id"]).mean()).sort_values(kind="stable")
    positions = np.rint(np.array([.25, .5, .75]) * (len(rank) - 1)).astype(int)
    return rank.iloc[positions].rename("lstm_capped_rmse").reset_index()


def failure_example(predictions):
    """Select the official endpoint with the largest positive LSTM error."""
    errors = signed_errors(predictions)
    i = errors["lstm"].idxmax()
    return pd.DataFrame({"prediction": predictions.loc[i, MODELS].astype(float),
                         "signed_error": errors.loc[i],
                         "nasa_penalty": nasa_penalty(errors.loc[i])}), predictions.loc[i, KEYS + ["RUL"]]


def verify_results(development, official):
    """Check coverage, provenance, score arithmetic and paired RMSE intervals."""
    manifest = development["manifest"]
    assert manifest == official["manifest"]
    assert manifest["inner_selected_epochs"] == [9, 6, 1, 6, 4]
    assert np.median(manifest["inner_selected_epochs"]) == manifest["final_epoch"]
    files = {"config.json": ROOT / "config.json", "folds.csv": ROOT / "data/folds.csv",
             "train_FD001.txt": ROOT / "data/raw/CMAPSSData/train_FD001.txt"}
    for name, digest in manifest["protocol"]["sha256"].items():
        file = files.get(name, ROOT / "src" / name)
        assert hashlib.sha256(file.read_bytes()).hexdigest() == digest, file

    for run, size, target in ((development, 20631, "RUL_capped"), (official, 100, "RUL")):
        predictions = run["predictions"]
        metrics = run["metrics"].set_index("model").loc[MODELS]
        assert len(predictions) == size and not predictions.duplicated(KEYS).any()
        assert sorted(predictions["unit_id"].unique()) == list(range(1, 101))
        assert np.isfinite(predictions[MODELS].to_numpy()).all() and (predictions[MODELS] >= 0).all().all()
        errors = signed_errors(predictions)
        np.testing.assert_allclose(errors, run["signed_errors"][MODELS], atol=1e-12)
        np.testing.assert_allclose(np.sqrt((errors ** 2).mean()), metrics["rmse_true"])
        np.testing.assert_allclose(errors.abs().mean(), metrics["mae_true"])
        np.testing.assert_allclose((errors > 0).mean() * 100, metrics["pct_late"])
        np.testing.assert_allclose(nasa_penalty(errors).sum(), metrics["nasa_score"])

        group = predictions["unit_id"]
        sizes = group.value_counts().sort_index().to_numpy()
        squared = (predictions[MODELS].sub(predictions[target], axis=0) ** 2).groupby(group).sum()
        draw = np.random.default_rng(42).integers(100, size=(2000, 100))
        boot = np.sqrt(squared.to_numpy()[draw].sum(axis=1) / sizes[draw].sum(axis=1)[:, None])
        estimates = np.sqrt(squared.sum() / size)
        metric = "rmse_capped" if target == "RUL_capped" else "rmse_true"
        intervals = run["bootstrap_95ci"].query("model == 'lstm' and metric == @metric").set_index("reference")
        for i, baseline in enumerate(MODELS[:-1]):
            expected = [estimates["lstm"] - estimates[baseline],
                        *np.percentile(boot[:, -1] - boot[:, i], [2.5, 97.5])]
            np.testing.assert_allclose(intervals.loc[baseline, ["estimate", "ci_low", "ci_high"]]
                                       .astype(float).to_numpy(), expected)

    oof = development["predictions"]
    folds = pd.read_csv(ROOT / "data/folds.csv").set_index("unit_id")["fold"]
    np.testing.assert_array_equal(oof["outer_fold"], oof["unit_id"].map(folds))
    np.testing.assert_array_equal(oof["RUL_capped"], oof["RUL"].clip(upper=125))
    scores = development["outer_fold_metrics"]
    summary = development["rmse_summary"].set_index("model").loc[MODELS]
    for name, target in (("capped", "RUL_capped"), ("true", "RUL")):
        errors = oof[MODELS].sub(oof[target], axis=0)
        fold_rmse = np.sqrt((errors ** 2).groupby(oof["outer_fold"]).mean())
        saved = scores.pivot(index="outer_fold", columns="model", values=f"rmse_{name}")[MODELS]
        np.testing.assert_allclose(fold_rmse, saved)
        np.testing.assert_allclose(fold_rmse.mean(), summary[f"mean_fold_rmse_{name}"])
        np.testing.assert_allclose(fold_rmse.std(), summary[f"sample_sd_fold_rmse_{name}"])
        np.testing.assert_allclose(np.sqrt((errors ** 2).mean()), summary[f"pooled_oof_rmse_{name}"])
    original = RESULTS / "m4_development"
    curves = development["inner_learning_curves"]
    for fold in range(5):
        prediction = pd.read_csv(original / f"outer_fold_{fold}_predictions.csv").sort_values(KEYS)
        expected = oof.loc[oof["outer_fold"] == fold].sort_values(KEYS)
        pd.testing.assert_frame_equal(prediction.reset_index(drop=True), expected.reset_index(drop=True))
        curve = pd.read_csv(original / f"inner_fold_{fold}_learning_curve.csv")
        expected = curves.loc[curves["outer_fold"] == fold]
        pd.testing.assert_frame_equal(curve, expected.reset_index(drop=True))
        assert int(curve.loc[curve["validation_rmse_capped"].idxmin(), "epoch"]) == manifest["inner_selected_epochs"][fold]


def save(figure, name):
    """Export a sharp PNG and an equivalent vector PDF."""
    figure.savefig(FIGURES / f"m4_science_{name}.png", dpi=300, facecolor="white", bbox_inches="tight")
    figure.savefig(FIGURES / f"m4_science_{name}.pdf", facecolor="white", bbox_inches="tight")
    plt.close(figure)


def model_legend():
    return [Line2D([], [], color=COLORS[m], label=LABELS[m]) for m in MODELS]


def learning_curves(curves):
    fig, axes = plt.subplots(2, 3, figsize=(8.1, 4.7), sharex=True, sharey=True, layout="constrained")
    for ax, (fold, data) in zip(axes.flat, curves.groupby("outer_fold")):
        ax.plot(data["epoch"], data["train_rmse_capped"], color="#0072B2", label="Training")
        ax.plot(data["epoch"], data["validation_rmse_capped"], color=COLORS["lstm"], label="Inner validation")
        selected = data["selected_epoch"].iloc[0]
        point = data.loc[data["epoch"] == selected, "validation_rmse_capped"].iloc[0]
        ax.axvline(selected, color="#66676B", linestyle=":", linewidth=1)
        ax.scatter(selected, point, color=COLORS["lstm"], zorder=3, s=22)
        ax.set_title(f"Outer fold {fold} · epoch {selected}", loc="left")
        ax.set_xticks([1, 4, 7, 10, 13])
        ax.set_xlim(.7, 14.3)
        ax.set_ylim(6.5, 35)
        ax.tick_params(labelbottom=True)
    axes[-1, -1].axis("off")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    axes[-1, -1].legend(handles, labels, loc="center")
    fig.supxlabel("Epoch")
    fig.supylabel("Capped RUL RMSE (cycles)")
    save(fig, "learning_curves")


def trajectories(predictions):
    selection = trajectory_engines(predictions)
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.2), sharey=True, layout="constrained")
    for ax, (rank, item) in zip(axes, zip([25, 50, 75], selection.itertuples(index=False))):
        engine = predictions.loc[predictions["unit_id"] == item.unit_id].sort_values("cycle")
        ax.plot(engine["cycle"], engine["RUL"], color="#222222", label="True RUL")
        ax.plot(engine["cycle"], engine["RUL_capped"], color="#555555", linestyle="--", label="Capped RUL")
        for model in MODELS:
            ax.plot(engine["cycle"], engine[model], color=COLORS[model], alpha=.92)
        ax.set_title(f"Engine {item.unit_id} · rank {rank}%", loc="left")
        ax.set_xlabel("Cycle")
    axes[0].set_ylabel("RUL (cycles)")
    truth, _ = axes[0].get_legend_handles_labels()
    fig.legend(handles=truth + model_legend(), loc="outside lower center", ncol=3)
    save(fig, "oof_trajectories")


def model_axis(ax, *, labels=True):
    ax.set_yticks(range(len(MODELS)), [LABELS[m] if labels else "" for m in MODELS])
    ax.invert_yaxis()
    ax.grid(axis="x", color="#E5E8EB", linewidth=.7)
    ax.set_axisbelow(True)


def development_comparison(summary):
    summary = summary.set_index("model").loc[MODELS]
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 3.1), layout="constrained")
    for j, (ax, target) in enumerate(zip(axes, ("capped", "true"))):
        for i, (model, row) in enumerate(summary.iterrows()):
            ax.errorbar(row[f"mean_fold_rmse_{target}"], i - .09,
                        xerr=row[f"sample_sd_fold_rmse_{target}"], color=COLORS[model], fmt="o", capsize=3)
            ax.scatter(row[f"pooled_oof_rmse_{target}"], i + .14, marker="D", s=28,
                       facecolors="white", edgecolors=COLORS[model])
        model_axis(ax, labels=j == 0)
        ax.set(title={"true": "Uncapped target", "capped": "Capped target"}[target], xlabel="RMSE (cycles)")
    fig.legend(handles=[Line2D([], [], color="#444444", marker="o", label="Fold mean ± sample SD"),
                       Line2D([], [], color="#444444", marker="D", markerfacecolor="white",
                              linestyle="none", label="Pooled out-of-fold")],
               ncol=2, loc="outside lower center")
    save(fig, "development_comparison")


def official_metrics(metrics):
    metric_names = [("rmse_true", "RMSE (cycles)"), ("mae_true", "MAE (cycles)"),
                    ("nasa_score", "NASA score (sum across 100 engines)")]
    official = metrics.set_index("model").loc[MODELS]
    for definitions, filename in ((metric_names[:2], "official_rmse_mae"), (metric_names[2:], "official_nasa")):
        fig, axes = plt.subplots(1, len(definitions), figsize=(8.1, 2.7), squeeze=False, layout="constrained")
        for j, (ax, (column, label)) in enumerate(zip(axes[0], definitions)):
            values = official[column]
            bars = ax.barh(range(4), values, color=[COLORS[m] for m in MODELS], height=.65)
            ax.bar_label(bars, fmt="%.2f", padding=4)
            model_axis(ax, labels=j == 0)
            ax.set(xlabel=label, xlim=(0, 1.18 * values.max()))
        save(fig, filename)


def paired_rmse(development, official):
    fig, axes = plt.subplots(1, 3, figsize=(9.3, 2.7), sharex=True, layout="constrained")
    panels = [(development, "rmse_capped", "Development · capped"),
              (development, "rmse_true", "Development · uncapped"),
              (official, "rmse_true", "Official test · uncapped")]
    for ax, (intervals, metric, title) in zip(axes, panels):
        for i, baseline in enumerate(MODELS[:-1]):
            row = intervals.query("model == 'lstm' and metric == @metric and reference == @baseline").iloc[0]
            ax.errorbar(row["estimate"], i, xerr=[[row["estimate"] - row["ci_low"]],
                                                [row["ci_high"] - row["estimate"]]],
                        fmt="o", color=COLORS[baseline], capsize=4)
        ax.axvline(0, color="#555555", linestyle="--", linewidth=1)
        ax.set_yticks(range(3), [LABELS[m] if ax is axes[0] else "" for m in MODELS[:-1]])
        ax.invert_yaxis()
        ax.set_title(title)
        ax.set_xlim(-4.15, 3.85)
    fig.supxlabel("LSTM minus reference RMSE (cycles)")
    save(fig, "paired_rmse")


def predicted_vs_true(predictions):
    fig, axes = plt.subplots(2, 2, figsize=(6.3, 6.0), sharex=True, sharey=True, layout="constrained")
    maximum = 10 * np.ceil(predictions[["RUL", *MODELS]].to_numpy().max() / 10)
    for ax, model in zip(axes.flat, MODELS):
        ax.plot([0, maximum], [0, maximum], color="#555555", linestyle="--", linewidth=1)
        ax.scatter(predictions["RUL"], predictions[model], color=COLORS[model], s=15, alpha=.68, linewidth=0)
        ax.set(xlim=(0, maximum), ylim=(0, maximum), title=LABELS[model], aspect="equal")
    fig.supxlabel("True RUL (cycles)")
    fig.supylabel("Predicted RUL (cycles)")
    save(fig, "official_predicted_vs_true")


def error_distributions(predictions):
    fig, axes = plt.subplots(1, 2, figsize=(8.3, 3.4), layout="constrained")
    errors = signed_errors(predictions)
    for model in MODELS:
        values = np.sort(errors[model].to_numpy())
        axes[0].step(values, 100 * np.arange(1, len(values) + 1) / len(values),
                     where="post", color=COLORS[model])
        late = values[values > 0]
        axes[1].step(np.r_[0., late], 100 * np.r_[len(late), np.arange(len(late), 0, -1)] / len(late),
                     where="pre", color=COLORS[model])
    axes[0].axvline(0, color="#555555", linestyle="--", linewidth=1)
    axes[0].set(xlabel="Signed error (cycles)", ylabel="Endpoints at or below error (%)")
    axes[1].set(xlabel="Positive error threshold (cycles)", ylabel="Late endpoints at or above threshold (%)",
                xlim=(0, 45))
    fig.legend(handles=model_legend(), loc="outside lower center", ncol=4)
    save(fig, "official_signed_errors")


def range_performance(ranges):
    fig, axes = plt.subplots(1, 2, figsize=(8.1, 3.6), layout="constrained")
    sizes = ranges.query("model == 'linear'").set_index("rul_range").loc[RANGES, "n"]
    labels = [f"{name.replace('>=', '≥')}\n$n={n}$" for name, n in zip(RANGES, sizes)]
    for ax, metric, ylabel in zip(axes, ["rmse", "bias"], ["RMSE (cycles)", "Mean signed error (cycles)"]):
        for model in MODELS:
            values = ranges.query("model == @model").set_index("rul_range").loc[RANGES, metric]
            ax.plot(range(len(labels)), values, marker="o", markersize=4, color=COLORS[model])
        ax.set_xticks(range(len(labels)), labels, fontsize=8)
        ax.set(xlabel="True RUL range (cycles)", ylabel=ylabel)
    axes[1].axhline(0, color="#555555", linestyle="--", linewidth=1)
    fig.legend(handles=model_legend(), loc="outside lower center", ncol=4)
    save(fig, "official_rul_ranges")


def failure_figure(predictions):
    table, endpoint = failure_example(predictions)
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 2.7), layout="constrained")
    fig.suptitle(f"Official engine {int(endpoint['unit_id'])} at cycle {int(endpoint['cycle'])}")
    for j, (ax, column, label) in enumerate(zip(
            axes, ["prediction", "nasa_penalty"], ["Predicted RUL (cycles)", "NASA score contribution"])):
        values = table[column]
        bars = ax.barh(range(4), values, color=[COLORS[m] for m in MODELS], height=.65)
        ax.bar_label(bars, fmt="%.1f", padding=4)
        model_axis(ax, labels=j == 0)
        ax.set(xlabel=label, xlim=(0, 1.24 * values.max()))
    axes[0].axvline(endpoint["RUL"], color="#222222", linestyle="--", linewidth=1, label="True RUL")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -.22), borderaxespad=0)
    save(fig, "official_engine40")


def main():
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "legend.frameon": False})
    development, official = load_run("development"), load_run("official_test")
    verify_results(development, official)
    learning_curves(development["inner_learning_curves"])
    trajectories(development["predictions"])
    development_comparison(development["rmse_summary"])
    official_metrics(official["metrics"])
    paired_rmse(development["bootstrap_95ci"], official["bootstrap_95ci"])
    predicted_vs_true(official["predictions"])
    error_distributions(official["predictions"])
    range_performance(official["by_rul_range"])
    failure_figure(official["predictions"])
    print("Verified saved M4 artifacts and exported ten PNG/PDF figure pairs.")


if __name__ == "__main__":
    main()
