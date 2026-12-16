"""Two figures of the group report, built only from saved notebook outputs.

m2_calibration_learning_curve.png : copied unchanged from notebook 02, Part F.
m3_paired_bootstrap.pdf           : paired 95% intervals printed by notebook 03,
                                    Part B (feature sets) and Part E (models).
No model is fitted and no data file is read.

Run from the repository root:  python -B -m report.report_figures
"""
import base64
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPORT = Path(__file__).resolve().parent
NOTEBOOKS = REPORT.parent / "notebooks"
FIGURES = REPORT / "figures"
INK, GREY, BLUE = "#222222", "#66676B", "#0072B2"
INTERVAL = r"([+-]\d+\.\d+).*?\[([+-]\d+\.\d+), ([+-]\d+\.\d+)\]"


def outputs(notebook):
    cells = json.loads((NOTEBOOKS / notebook).read_text(encoding="utf-8"))["cells"]
    for cell in cells:
        for out in cell.get("outputs", []):
            data = out.get("data", {})
            yield "".join(out.get("text", data.get("text/plain", ""))), data.get("image/png")


def copy_module2_figure():
    images = [png for _, png in outputs("02_baseline_models.ipynb") if png]
    assert len(images) == 1
    (FIGURES / "m2_calibration_learning_curve.png").write_bytes(base64.b64decode("".join(images[0])))


def module3_intervals():
    text = "\n".join(t for t, _ in outputs("03_features_ensembles.ipynb"))
    wanted = [
        ("RF, 13 sensors + s14 (14 features)", r"RF_tuned \| F1_base\+s14 \(14\)\s*:"),
        ("RF, multiscale, 13 sensors (52)", r"RF_tuned \| F2_multiscale_13 \(52\)\s*:"),
        ("RF, multiscale, 14 sensors (56)", r"RF_tuned \| F3_multiscale_14 \(56\)\s*:"),
        ("Boosting, tuned (56)", r"M3_HistGBDT_Grid\s"),
        ("SVR, tuned (56)", r"M3_SVR_Grid\s"),
        ("Bagged SVR (56)", r"M3_Bagging_SVR\s"),
        ("Voting, uniform (56)", r"M3_Voting_Uniform\s"),
        ("Stacking (56)", r"M3_Stacking_Ridge\s"),
    ]
    rows = []
    for label, pattern in wanted:
        match = re.search(r"(?<![A-Za-z])" + pattern + r"[^\S\n]*" + INTERVAL, text)
        rows.append((label, *map(float, match.groups())))
    return rows


def plot_module3():
    rows = module3_intervals()
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 9, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.3, 2.75))
    for y, (label, mid, low, high) in enumerate(rows):
        clear = high < 0 or low > 0
        ax.plot([low, high], [y, y], color=BLUE if clear else GREY, lw=2, solid_capstyle="round", zorder=2)
        ax.plot(mid, y, "o", ms=7, mew=1.6, color=BLUE if clear else GREY, mfc=BLUE if clear else "white", zorder=3)
        ax.text(0.62, y, f"{mid:+.2f} [{low:+.2f}, {high:+.2f}]".replace("-", "−"), va="center", color=INK, fontsize=8)
    ax.axvline(0, color=INK, lw=0.8, ls="--", zorder=1)
    ax.axhline(2.5, color="#CCCCCC", lw=0.6)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(-1.6, 1.35)
    ax.set_xticks([-1.5, -1, -0.5, 0, 0.5])
    ax.set_xlabel("RMSE difference from the tuned random forest with 13 features (cycles); negative is better", color=INK)
    ax.xaxis.set_label_coords(0.35, -0.16)
    ax.tick_params(colors=INK, length=0)
    ax.grid(axis="x", color="#E6E6E6", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    fig.savefig(FIGURES / "m3_paired_bootstrap.pdf", bbox_inches="tight")
    plt.close(fig)
    return rows


if __name__ == "__main__":
    copy_module2_figure()
    for row in plot_module3():
        print(row)
