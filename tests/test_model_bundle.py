from __future__ import annotations

import os
import tempfile
import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from pharmatoxai.model_bundle import load_model_bundle, save_model_bundle
from pharmatoxai.model_persistence import load_model


class TestModelBundle(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.X = pd.DataFrame(
            rng.normal(size=(40, 4)),
            columns=["a", "b", "c", "d"],
        )
        self.y = pd.Series(
            1.5 * self.X["a"] - 0.5 * self.X["b"] + rng.normal(0, 0.1, 40),
            name="target",
        )
        self.X_train = self.X.iloc[:30].copy()
        self.X_test = self.X.iloc[30:].copy()
        self.y_train = self.y.iloc[:30].copy()
        self.y_test = self.y.iloc[30:].copy()

        self.model = RandomForestRegressor(
            n_estimators=20,
            random_state=42,
        ).fit(self.X_train, self.y_train)

    def test_bundle_round_trip_contains_complete_experiment(self):
        scaler = StandardScaler().fit(self.X_train)
        cv_results = {"test_score": np.array([0.7, 0.8, 0.75])}
        ad_flags = pd.DataFrame(
            {"OOD": [False] * len(self.X_test)},
            index=self.X_test.index,
        )
        ad_thresholds = {"KNN": 2.5}
        ad_artifacts = {"k": 5, "train_features": list(self.X_train.columns)}
        metrics = {"R2": 0.8, "RMSE": 0.2}
        metadata = {"endpoint": "example_activity"}

        with tempfile.TemporaryDirectory() as tmpdir:
            bundle_path = save_model_bundle(
                model=self.model,
                X_train=self.X_train,
                X_test=self.X_test,
                y_train=self.y_train,
                y_test=self.y_test,
                output_path=tmpdir,
                model_name="rf_complete",
                scaler=scaler,
                cv_results=cv_results,
                ad_flags=ad_flags,
                ad_thresholds=ad_thresholds,
                ad_artifacts=ad_artifacts,
                metrics=metrics,
                metadata=metadata,
                task_type="regression",
            )

            self.assertEqual(bundle_path, os.path.join(tmpdir, "rf_complete.pkl"))
            self.assertTrue(os.path.isfile(bundle_path))
            self.assertFalse(os.path.exists(os.path.join(tmpdir, "rf_complete")))

            loaded = load_model_bundle(bundle_path, verbose=False)

            self.assertIn("model", loaded)
            self.assertIn("X_train", loaded)
            self.assertIn("X_test", loaded)
            self.assertIn("y_train", loaded)
            self.assertIn("y_test", loaded)
            self.assertIn("scaler", loaded)
            self.assertIn("cv_results", loaded)
            self.assertIn("ad_flags", loaded)
            self.assertIn("ad_thresholds", loaded)
            self.assertIn("ad_artifacts", loaded)
            self.assertIn("metrics", loaded)
            self.assertEqual(loaded["metadata"]["endpoint"], "example_activity")

            expected = self.model.predict(self.X_test)
            observed = loaded["model"].predict(loaded["X_test"])
            np.testing.assert_allclose(expected, observed)

    def test_existing_load_model_opens_bundle_transparently(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bundle_path = save_model_bundle(
                model=self.model,
                X_train=self.X_train,
                X_test=self.X_test,
                y_train=self.y_train,
                y_test=self.y_test,
                output_path=tmpdir,
                model_name="rf_transparent",
                task_type="regression",
            )

            loaded = load_model(
                bundle_path,
                load_data=True,
                load_scaler=True,
                load_cv_results=True,
                load_ad_info=True,
                load_metrics=True,
                verbose=False,
            )

            self.assertIn("model", loaded)
            self.assertEqual(loaded["metadata"]["model_name"], "rf_transparent")
            np.testing.assert_allclose(
                self.model.predict(self.X_test),
                loaded["model"].predict(loaded["X_test"]),
            )

    def test_bundle_path_requires_pickle_extension(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_path = os.path.join(tmpdir, "model.parquet")
            with self.assertRaises(ValueError):
                save_model_bundle(
                    model=self.model,
                    X_train=self.X_train,
                    X_test=self.X_test,
                    y_train=self.y_train,
                    y_test=self.y_test,
                    bundle_path=bad_path,
                    model_name="bad_extension",
                    task_type="regression",
                )


if __name__ == "__main__":
    unittest.main()
