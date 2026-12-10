"""Sanity tests of the Module 1 hand-off. Run from anywhere: ``python tests/test_module1.py``.

Only train_FD001.txt is read. The final-evaluation function is exercised on a
synthetic stand-in built from training engines, never on the real test files.
"""
from __future__ import annotations

import copy
import io
import re
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OPENED: list[str] = []          # every file opened while the tests run
sys.addaudithook(lambda event, args: OPENED.append(str(args[0])) if event == "open" else None)

from sklearn.linear_model import LinearRegression  # noqa: E402

from src import evaluation as ev  # noqa: E402
from src import preprocessing as pp  # noqa: E402

CFG = pp.load_config()
RAW = pp.load_data("FD001", "train")
TRAIN = pp.add_rul(RAW, cap=CFG["rul_cap"])
FEATS = pp.build_features(TRAIN, CFG)
FCOLS = CFG["feature_columns"]


def reference_features(df: pd.DataFrame, sensors: list[str], window: int, k: int) -> np.ndarray:
    """Independent re-implementation with plain loops (no pandas groupby), used as a reference."""
    out = np.empty((len(df), len(sensors)))
    pos = 0
    for _, g in df.groupby("unit_id", sort=False):
        x = g[sensors].to_numpy(dtype=float)
        dev = np.empty_like(x)
        for t in range(len(x)):
            dev[t] = x[t] - x[:min(t + 1, k)].mean(axis=0)          # baseline: first k cycles, or cycles so far
        for t in range(len(x)):
            out[pos + t] = dev[max(0, t - window + 1):t + 1].mean(axis=0)  # trailing window
        pos += len(x)
    return out


def test_reload():
    assert RAW.shape == (20631, 26)
    assert RAW["unit_id"].nunique() == 100
    assert RAW.isna().sum().sum() == 0
    assert CFG["selected_features"] == ["s2", "s3", "s4", "s7", "s8", "s9", "s11", "s12", "s13", "s15", "s17", "s20", "s21"]
    assert FCOLS == [f"{s}_mean10" for s in CFG["selected_features"]] == pp.feature_names(CFG)
    assert list(FEATS.columns) == ["unit_id", "cycle", "RUL", "RUL_capped"] + FCOLS
    assert sorted(CFG["selected_features"] + CFG["dropped_features"]) == sorted(CFG["raw_columns"][2:])
    return f"{RAW.shape[0]} rows, {RAW['unit_id'].nunique()} engines, {len(FCOLS)} features: {FCOLS}"


def test_targets_match_notebook():
    # Notebook C1 / D1 outputs: RUL 0..361, mean 107.8, median 103; 8131 rows at the cap; engine 1 starts at 191.
    assert TRAIN["RUL"].min() == 0 and TRAIN["RUL"].max() == 361
    assert round(TRAIN["RUL"].mean(), 1) == 107.8 and TRAIN["RUL"].median() == 103
    assert TRAIN.loc[TRAIN["unit_id"] == 1, "RUL"].head(3).tolist() == [191, 190, 189]
    assert (TRAIN.groupby("unit_id")["RUL"].last() == 0).all()
    assert TRAIN["RUL_capped"].max() == 125 and int((TRAIN["RUL_capped"] == 125).sum()) == 8131
    assert (TRAIN["RUL_capped"] == TRAIN["RUL"].clip(upper=125)).all()
    assert "RUL" in pp.add_rul(RAW, cap=None).columns and "RUL_capped" not in pp.add_rul(RAW, cap=None).columns
    return "RUL 0..361, mean 107.8, median 103; RUL_capped max 125 with 8131 rows at the cap"


def test_features_match_notebook():
    # Notebook G2 table: s4, window 10, baseline_k 20, engine 1, cycles 1..12.
    nb = [0.00, 0.64, 0.94, 0.56, 1.05, 0.20, -0.39, -0.43, -1.06, -0.99, -1.01, -1.19]
    got = FEATS.loc[FEATS["unit_id"] == 1, "s4_mean10"].head(12).round(2).tolist()
    assert np.allclose(got, nb), got
    ref = reference_features(RAW, CFG["selected_features"], 10, 20)
    diff = float(np.abs(FEATS[FCOLS].to_numpy() - ref).max())
    assert diff < 1e-8, diff
    assert FEATS[FCOLS].isna().sum().sum() == 0 and len(FEATS) == len(RAW)
    assert (FEATS.groupby("unit_id")[FCOLS].head(1) == 0).all().all()     # cycle 1: value minus itself
    return f"notebook table reproduced; max |difference| vs independent loop implementation = {diff:.1e}"


def test_causal_and_per_engine():
    worst_cut, worst_alone = 0.0, 0.0
    for u in (1, 39, 69):                                   # 39 = shortest engine, 69 = longest
        one = RAW[RAW["unit_id"] == u]
        cut = one.iloc[:len(one) // 2]                      # future removed, like a test engine
        worst_alone = max(worst_alone, float(np.abs(pp.build_features(one, CFG)[FCOLS] - FEATS.loc[one.index, FCOLS]).to_numpy().max()))
        worst_cut = max(worst_cut, float(np.abs(pp.build_features(cut, CFG)[FCOLS] - FEATS.loc[cut.index, FCOLS]).to_numpy().max()))
    assert worst_cut == 0.0 and worst_alone == 0.0
    return "features unchanged when the engine's future is removed (0.0) and when other engines are removed (0.0)"


def test_baseline_fallback_and_guards():
    short = RAW[(RAW["unit_id"] == 1) & (RAW["cycle"] <= 7)]          # engine shorter than baseline_k = 20
    f = pp.build_features(short, CFG)
    x = short["s4"].to_numpy(dtype=float)
    dev = np.array([x[t] - x[:t + 1].mean() for t in range(len(x))])    # baseline = mean of cycles seen so far
    assert f[FCOLS].isna().sum().sum() == 0
    assert np.allclose(f["s4_mean10"], [dev[:t + 1].mean() for t in range(len(x))])
    for bad, word in [(RAW[RAW["cycle"] >= 5], "cycle 1"), (RAW.drop(index=10), "contiguous")]:
        try:
            pp.build_features(bad, CFG)
            raise AssertionError("expected a ValueError")
        except ValueError as err:
            assert word in str(err)
    return "engine with 7 cycles: no missing value, baseline = mean of cycles so far; bad inputs rejected"


def test_folds():
    folds = pp.load_folds(CFG)
    assert list(folds.columns) == ["unit_id", "fold"]
    assert len(folds) == 100 and folds["unit_id"].is_unique
    assert set(folds["unit_id"]) == set(RAW["unit_id"])
    assert folds["fold"].value_counts().sort_index().to_dict() == {0: 20, 1: 20, 2: 20, 3: 20, 4: 20}
    splits = pp.fold_splits(FEATS, CFG)
    units = FEATS["unit_id"].to_numpy()
    seen = np.zeros(len(FEATS), dtype=int)
    for tr, va in splits:
        assert not set(units[tr]) & set(units[va])                    # no engine on both sides
        assert len(set(units[tr])) == 80 and len(set(units[va])) == 20
        assert len(tr) + len(va) == len(FEATS)
        seen[va] += 1
    assert (seen == 1).all()                                           # every row validated exactly once
    return "100 engines, each in exactly one fold, 20 per fold; 80/20 engines per split with no overlap"


def test_pipeline_is_unfitted_and_scaler_inside():
    pipe = pp.make_pipeline(LinearRegression(), CFG)
    assert [name for name, _ in pipe.steps] == ["scale", "model"]
    assert not hasattr(pipe.named_steps["scale"], "mean_")
    tr, _ = pp.fold_splits(FEATS, CFG)[0]
    pipe.fit(FEATS[FCOLS].iloc[tr], FEATS["RUL_capped"].iloc[tr])
    assert np.allclose(pipe.named_steps["scale"].mean_, FEATS[FCOLS].iloc[tr].mean().to_numpy())  # train fold only
    assert not np.allclose(pipe.named_steps["scale"].mean_, FEATS[FCOLS].mean().to_numpy())
    return "pipeline = scale -> model, unfitted; after fit the scaler statistics are those of the training fold"


def test_metrics():
    assert ev.rmse([0, 0], [3, -4]) == np.sqrt(12.5)
    assert np.isclose(ev.nasa_score([0, 0], [-10, 10]), np.exp(10 / 13) - 1 + np.exp(1) - 1)
    assert ev.nasa_score([5], [5]) == 0.0
    y = TRAIN["RUL"].to_numpy()
    tab = ev.error_by_rul_range(y, y + 2.0)
    assert tab.index.tolist() == ["0-25", "26-50", "51-75", "76-100", "101-124", ">=125"]
    assert tab["n"].tolist() == [2600, 2500, 2500, 2500, 2400, 8131]           # notebook D1a counts
    assert np.allclose(tab["rmse"], 2.0) and np.allclose(tab["bias"], 2.0) and np.allclose(tab["pct_late"], 100)
    return f"rmse, nasa_score and RUL ranges check out; rows per range {tab['n'].tolist()}"


def test_readme_example():
    code = re.search(r"### Usage example\s+```python\n(.*?)```", (ROOT / "README_M1.md").read_text(encoding="utf-8"), re.S).group(1)
    buf, scope = io.StringIO(), {}
    with redirect_stdout(buf):
        exec(code, scope)
    first = buf.getvalue().splitlines()[0]
    assert first == "RMSE vs RUL_capped: 18.09 | RMSE vs true RUL: 50.54", first     # notebook H4b / H4e
    fold_rmse = [round(ev.rmse(scope["y"].iloc[va], scope["pred"][va]), 2) for _, va in pp.fold_splits(scope["df"], CFG)]
    assert fold_rmse == [19.09, 17.07, 17.58, 19.03, 17.59], fold_rmse                # notebook H4a per-fold values
    return f"README example prints '{first}'; per-fold RMSE {fold_rmse} = notebook"


def test_evaluate_last_cycle_on_synthetic_stand_in():
    """Cut each TRAINING engine at a random cycle to imitate a test set (real test files untouched)."""
    rng = np.random.default_rng(CFG["random_state"])
    life = RAW.groupby("unit_id")["cycle"].max()
    cut = pd.Series({u: int(rng.integers(5, n)) for u, n in life.items()})       # some engines shorter than 20 cycles
    fake_test = RAW[RAW["cycle"] <= RAW["unit_id"].map(cut)]
    true_rul = (life - cut).to_numpy()
    model = pp.make_pipeline(LinearRegression(), CFG).fit(FEATS[FCOLS], FEATS["RUL_capped"])
    with tempfile.TemporaryDirectory() as tmp:
        fake_test.to_csv(Path(tmp) / "test_FDSYN.txt", sep=" ", header=False, index=False)
        np.savetxt(Path(tmp) / "RUL_FDSYN.txt", true_rul, fmt="%d ")
        cfg = copy.deepcopy(CFG)
        cfg["paths"]["data_dir"] = tmp
        res = ev.evaluate_last_cycle(model, fd="FDSYN", cfg=cfg)
    rows = FEATS[FEATS["cycle"] == FEATS["unit_id"].map(cut)]                     # same rows in the full features
    expected = np.clip(model.predict(rows[FCOLS]), 0, None)
    assert res["n_engines"] == 100 and res["shortest_trajectory"] == int(cut.min())
    assert np.allclose(res["predictions"]["rul_pred"], expected)
    assert np.isclose(res["rmse"], ev.rmse(true_rul, expected)) and np.isclose(res["nasa_score"], ev.nasa_score(true_rul, expected))
    return (f"runs on 100 truncated training engines (shortest {int(cut.min())} cycles, {int((cut < 20).sum())} shorter than 20); "
            "predictions equal those at the same cycles of the full trajectories")


def test_only_evaluation_reads_test_files():
    try:                                                    # the lock: other modules cannot load the test split
        pp.load_data("FD001", "test")
        raise AssertionError("expected a PermissionError")
    except PermissionError:
        pass
    sources = {p.name: p.read_text(encoding="utf-8") for p in (ROOT / "src").glob("*.py")}
    pattern = re.compile(r"final_evaluation\s*=\s*True|RUL_\{fd\}\.txt\"")     # unlocks test / reads the RUL file
    users = sorted(name for name, text in sources.items() if pattern.search(text))
    assert users == ["evaluation.py"], users
    data_dir = (ROOT / CFG["paths"]["data_dir"]).resolve()
    opened = sorted({Path(p).name for p in OPENED if Path(p).suffix == ".txt" and Path(p).resolve().parent == data_dir})
    assert opened == ["train_FD001.txt"], opened
    return (f"load_data(split='test') is refused outside evaluation.py; only evaluation.py unlocks it or reads the RUL file; "
            f"raw files opened during all tests = {opened}")


TESTS = [test_reload, test_targets_match_notebook, test_features_match_notebook, test_causal_and_per_engine,
         test_baseline_fallback_and_guards, test_folds, test_pipeline_is_unfitted_and_scaler_inside, test_metrics,
         test_readme_example, test_evaluate_last_cycle_on_synthetic_stand_in, test_only_evaluation_reads_test_files]

if __name__ == "__main__":
    import sklearn
    print(f"pandas {pd.__version__} | scikit-learn {sklearn.__version__} | numpy {np.__version__}")
    for test in TESTS:
        print(f"PASS  {test.__name__}: {test()}")
    print(f"\nAll {len(TESTS)} tests passed.")
