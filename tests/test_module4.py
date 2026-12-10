"""Focused M4 tests. The official NASA test files are never opened."""

import csv
import json
import math
import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import evaluation
from src.preprocessing import PROJECT_ROOT, add_rul, build_features, fold_splits, load_config


class SequenceTests(unittest.TestCase):
    features = ["s2_mean10"]

    def frame(self):
        return pd.DataFrame({
            "unit_id": [2, 1, 2, 1, 1],
            "cycle": [2, 2, 1, 1, 3],
            "s2_mean10": [110., 20., 100., 10., 30.],
            "RUL": [0, 1, 1, 2, 0],
            "RUL_capped": [0, 1, 1, 2, 0],
            "failure_cycle": [2, 3, 2, 3, 3],
        })

    def test_padding_engine_boundaries_target_alignment_and_last_only(self):
        from src.sequence import build_sequences, fit_scaler

        frame = self.frame()
        scaler = fit_scaler(frame, self.features, [1])
        windows, endpoints = build_sequences(frame, self.features, scaler)
        self.assertEqual(windows.shape, (5, 20, 1))
        recovered = windows[:, :, 0] * scaler.scale_[0] + scaler.mean_[0]
        np.testing.assert_allclose(recovered[0], [10] * 20, atol=1e-5)
        np.testing.assert_allclose(recovered[2], [10] * 18 + [20, 30], atol=1e-5)
        np.testing.assert_allclose(recovered[3], [100] * 20, atol=1e-5)
        self.assertEqual(endpoints[["unit_id", "cycle", "RUL"]].values.tolist(),
                         [[1, 1, 2], [1, 2, 1], [1, 3, 0], [2, 1, 1], [2, 2, 0]])
        last, last_keys = build_sequences(frame, self.features, scaler, last_only=True)
        np.testing.assert_array_equal(last, windows[[2, 4]])
        self.assertEqual(last_keys[["unit_id", "cycle"]].values.tolist(), [[1, 3], [2, 2]])

    def test_training_rows_only_and_target_columns_are_never_inputs(self):
        from src.sequence import build_sequences, fit_scaler

        frame = self.frame()
        scaler = fit_scaler(frame, self.features, [1])
        np.testing.assert_allclose(scaler.mean_, [20.])
        self.assertEqual(scaler.n_samples_seen_, 3)
        before, _ = build_sequences(frame, self.features, scaler)
        frame[["RUL", "RUL_capped", "failure_cycle"]] = -999
        after, _ = build_sequences(frame, self.features, scaler)
        np.testing.assert_array_equal(before, after)
        for column in ("unit_id", "cycle", "RUL", "RUL_capped", "failure_cycle"):
            with self.subTest(column=column), self.assertRaises(ValueError):
                fit_scaler(frame, [column], [1])

    def test_perturbing_future_raw_values_preserves_earlier_m1_windows(self):
        from src.sequence import build_sequences, fit_scaler

        cfg = load_config()
        features = cfg["feature_columns"]
        rows = [{"unit_id": u, "cycle": c, **{s: float(u * c) for s in cfg["selected_features"]}}
                for u in (1, 2) for c in range(1, 26)]
        raw = pd.DataFrame(rows)
        before_features = build_features(add_rul(raw), cfg)
        scaler = fit_scaler(before_features, features, [1])
        before, keys = build_sequences(before_features, features, scaler)
        raw.loc[(raw["unit_id"] == 2) & (raw["cycle"] > 19), cfg["selected_features"]] += 1000
        after, _ = build_sequences(build_features(add_rul(raw), cfg), features, scaler)
        earlier = (keys["unit_id"] == 2) & (keys["cycle"] <= 19)
        np.testing.assert_array_equal(after[earlier], before[earlier])
        self.assertEqual(before.shape, (50, 20, 13))

    def test_frozen_outer_and_deterministic_inner_engines_are_disjoint(self):
        from src.sequence import inner_split

        with (PROJECT_ROOT / "data/folds.csv").open(newline="", encoding="utf-8") as file:
            frame = pd.DataFrame([(int(r["unit_id"]), 1) for r in csv.DictReader(file)],
                                 columns=["unit_id", "cycle"])
        splits = fold_splits(frame)
        for fold, (train, validation) in enumerate(splits):
            inner_train, inner_validation = inner_split(frame, splits, fold)
            self.assertEqual(tuple(map(len, (train, validation, inner_train, inner_validation))),
                             (80, 20, 60, 20))
            self.assertTrue(set(inner_train).isdisjoint(inner_validation))
            self.assertTrue(set(train).isdisjoint(validation))
            self.assertEqual(set(train), set(inner_train) | set(inner_validation))


class EvaluationTests(unittest.TestCase):
    def test_rmse_nasa_and_signed_error(self):
        from src.m4_results import score_predictions

        table = pd.DataFrame({"unit_id": [1, 2], "RUL": [20., 20.], "model": [7., 30.]})
        scores = score_predictions(table, ["model"]).iloc[0]
        self.assertAlmostEqual(scores["rmse_true"], math.sqrt((13**2 + 10**2) / 2))
        self.assertAlmostEqual(scores["mae_true"], 11.5)
        self.assertAlmostEqual(scores["bias_true"], -1.5)
        self.assertAlmostEqual(scores["nasa_score"], 2 * math.expm1(1))
        self.assertGreater(evaluation.nasa_score([20.], [30.]), evaluation.nasa_score([20.], [10.]))

    def test_alignment_is_by_engine_and_cycle_and_rejects_bad_keys(self):
        keys = pd.DataFrame({"unit_id": [1, 1, 2], "cycle": [1, 2, 1]})
        predictions = keys.assign(model=[-2., 12., 21.]).iloc[::-1]
        aligned = evaluation.align_predictions(keys, predictions)
        self.assertEqual(aligned["model"].tolist(), [0., 12., 21.])
        with self.assertRaises(ValueError):
            evaluation.align_predictions(keys, predictions.assign(cycle=1))
        with self.assertRaises(ValueError):
            evaluation.align_predictions(keys, predictions.iloc[:-1])

    def test_official_interface_with_synthetic_data_only(self):
        cfg = load_config()
        raw = pd.DataFrame({"unit_id": [2, 1, 1], "cycle": [1, 1, 2]})
        predictions = pd.DataFrame({"unit_id": [2, 1], "cycle": [1, 2], "model": [9., -2.]})
        with tempfile.TemporaryDirectory() as path:
            (Path(path) / "RUL_FD001.txt").write_text("4\n7\n", encoding="utf-8")
            with patch.object(evaluation, "load_data", return_value=raw) as fake_loader:
                cfg["paths"]["data_dir"] = path
                result = evaluation.evaluate_last_cycle(
                    cfg=cfg, trajectory_predictor=lambda history: predictions, expected_engines=2)
                self.assertEqual(result[["unit_id", "cycle", "RUL", "model"]].values.tolist(),
                                 [[1, 2, 4, 0], [2, 1, 7, 9]])
                fake_loader.assert_called_once_with("FD001", split="test", cfg=cfg, final_evaluation=True)
                fake_loader.return_value = raw.assign(unit_id=[3, 1, 1])
                with self.assertRaisesRegex(ValueError, "engine IDs"):
                    evaluation.evaluate_last_cycle(
                        cfg=cfg, trajectory_predictor=lambda history: predictions, expected_engines=2)

    def test_paired_bootstrap_uses_same_engines(self):
        from src.m4_results import bootstrap_intervals

        table = pd.DataFrame({"unit_id": [1, 1, 2], "RUL": [6., 10., 20.],
                              "lstm": [5., 9., 18.], "linear": [5., 9., 18.]})
        intervals = bootstrap_intervals(table, ["lstm", "linear"], repeats=60)
        paired = intervals.loc[intervals["reference"] == "linear"]
        self.assertGreater(len(paired), 0)
        np.testing.assert_array_equal(paired[["estimate", "ci_low", "ci_high"]], 0.)


class TrainingTests(unittest.TestCase):
    def test_prediction_shape_and_seed_reproducibility(self):
        from src.deep_learning import predict, train_lstm

        x = np.arange(6 * 20 * 13, dtype=np.float32).reshape(6, 20, 13) / 2000
        y = np.arange(6, dtype=np.float32)
        first, epoch, history = train_lstm(x[:4], y[:4], validation=(x[4:], y[4:]), max_epochs=2)
        second, _, _ = train_lstm(x[:4], y[:4], validation=(x[4:], y[4:]), max_epochs=2)
        self.assertIn(epoch, (1, 2))
        self.assertEqual(len(history), 2)
        predictions = predict(first, x[4:])
        self.assertEqual(predictions.shape, (2,))
        self.assertTrue(np.isfinite(predictions).all())
        np.testing.assert_array_equal(predictions, predict(second, x[4:]))

    def test_readonly_pandas_targets_do_not_create_readonly_tensors(self):
        from src.deep_learning import train_lstm

        targets = pd.Series([50, 49]).to_numpy()
        targets.flags.writeable = False
        windows = np.zeros((2, 20, 13), dtype=np.float32)
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            train_lstm(windows, targets, max_epochs=1)
        np.testing.assert_array_equal(targets, [50, 49])


class BaselineTests(unittest.TestCase):
    def test_m3_port_matches_original_feature_cell(self):
        from src.m4_baselines import build_multiscale_features

        with (PROJECT_ROOT / "notebooks/03_features_ensembles.ipynb").open(encoding="utf-8") as file:
            notebook = json.load(file)
        cell = next(cell for cell in notebook["cells"] if cell["id"] == "448115c6")
        # Load the historical function only. The remainder of the cell is an experiment.
        original = "".join(cell["source"]).split("\ndf_ms14,", maxsplit=1)[0]
        namespace = {"np": np, "pd": pd, "build_features": build_features}
        exec(compile(original, "M3 feature function", "exec"), namespace)
        cfg = load_config()
        rng = np.random.default_rng(42)
        raw = pd.DataFrame(rng.normal(size=(90, 21)), columns=[f"s{i}" for i in range(1, 22)])
        raw["unit_id"] = np.repeat([1, 2, 3], 30)
        raw["cycle"] = np.tile(np.arange(1, 31), 3)
        for frame in (raw, add_rul(raw)):
            base = build_features(frame, cfg)
            expected, features = namespace["build_multiscale_features"](frame, cfg)
            actual = build_multiscale_features(frame, base, cfg)
            metadata = [column for column in ("unit_id", "cycle", "RUL", "RUL_capped") if column in frame]
            pd.testing.assert_frame_equal(actual, expected[metadata + features], check_exact=True)

    def test_stacking_has_grouped_inner_partitions_and_frozen_parameters(self):
        from src.m4_baselines import baseline_models
        from src.preprocessing import load_folds

        frame = load_folds()[["unit_id"]].loc[lambda data: data.index.repeat(2)].reset_index(drop=True)
        cfg = load_config()
        for train, _ in fold_splits(frame, cfg):
            outer_training = frame.iloc[train]
            models = baseline_models(outer_training, cfg)
            forest = models["m2_rf"].named_steps["model"]
            self.assertEqual((forest.n_estimators, forest.max_depth, forest.min_samples_leaf,
                              forest.max_features), (300, 10, 15, "sqrt"))
            stack = models["m3_stacking"]
            self.assertEqual(len(stack.cv), 4)
            self.assertTrue(stack.final_estimator.positive)
            self.assertEqual(stack.final_estimator.alpha, 10.)
            for name, pipe in stack.estimators:
                self.assertEqual(list(pipe.named_steps), ["scaler", "model"], name)
            seen = np.zeros(len(outer_training), dtype=int)
            for inner_train, inner_val in stack.cv:
                training_ids = set(outer_training.iloc[inner_train]["unit_id"])
                validation_ids = set(outer_training.iloc[inner_val]["unit_id"])
                self.assertEqual((len(training_ids), len(validation_ids)), (60, 20))
                self.assertTrue(training_ids.isdisjoint(validation_ids))
                seen[inner_val] += 1
            np.testing.assert_array_equal(seen, 1)


if __name__ == "__main__":
    unittest.main()
