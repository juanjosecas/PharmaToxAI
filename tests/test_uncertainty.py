import json
import unittest

import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import VarianceThreshold
from sklearn.pipeline import Pipeline

from pharmatoxai.uncertainty import (
    apply_regression_uncertainty,
    calibrate_regression_uncertainty,
    conformal_quantile,
    fit_binned_residual_uncertainty,
    fit_scaled_conformal,
    fit_split_conformal,
    predict_regression_with_uncertainty,
    tree_ensemble_std,
)


class TestRegressionUncertainty(unittest.TestCase):
    def test_conformal_quantile_uses_finite_sample_rank(self):
        values = np.arange(1.0, 11.0)
        # ceil((10 + 1) * 0.8) = 9 -> ninth order statistic
        self.assertEqual(conformal_quantile(values, confidence=0.8), 9.0)

    def test_split_conformal_artifact_is_json_serializable(self):
        y_pred = np.arange(20.0)
        y_true = y_pred + np.linspace(-1.0, 1.0, 20)

        artifact = fit_split_conformal(y_true, y_pred, confidence=0.90)
        json.dumps(artifact)

        out = apply_regression_uncertainty([1.0, 2.0], artifact)
        self.assertTrue(np.all(out["lower"] <= out["prediction"]))
        self.assertTrue(np.all(out["upper"] >= out["prediction"]))

    def test_binned_residual_intervals_capture_heteroscedasticity(self):
        rng = np.random.default_rng(42)
        y_pred = np.linspace(0.0, 10.0, 400)
        residual = np.where(
            y_pred < 5.0,
            rng.normal(0.0, 0.1, len(y_pred)),
            rng.normal(0.0, 1.0, len(y_pred)),
        )
        y_true = y_pred + residual

        artifact = fit_binned_residual_uncertainty(
            y_true,
            y_pred,
            confidence=0.90,
            n_bins=4,
            min_bin_size=20,
        )

        low = np.mean([row["half_width"] for row in artifact["bins"][:2]])
        high = np.mean([row["half_width"] for row in artifact["bins"][2:]])
        self.assertGreater(high, low)

    def test_scaled_conformal_width_depends_on_scale(self):
        y_pred = np.zeros(50)
        scale = np.linspace(0.1, 1.0, 50)
        y_true = 0.5 * scale

        artifact = fit_scaled_conformal(
            y_true,
            y_pred,
            scale,
            confidence=0.90,
        )
        out = apply_regression_uncertainty(
            [0.0, 0.0],
            artifact,
            scale=[0.1, 1.0],
        )

        self.assertGreater(
            out.loc[1, "uncertainty"],
            out.loc[0, "uncertainty"],
        )

    def test_tree_conformal_supports_pipeline_and_target_transform(self):
        rng = np.random.default_rng(7)
        X = pd.DataFrame(
            rng.normal(size=(140, 4)),
            columns=["a", "b", "c", "d"],
        )
        y = np.exp(
            0.25 * X["a"].to_numpy()
            - 0.15 * X["b"].to_numpy()
            + rng.normal(scale=0.1, size=len(X))
        )

        pipeline = Pipeline(
            [
                ("variance", VarianceThreshold()),
                (
                    "estimator",
                    RandomForestRegressor(
                        n_estimators=30,
                        random_state=42,
                    ),
                ),
            ]
        )
        model = TransformedTargetRegressor(
            regressor=pipeline,
            func=np.log1p,
            inverse_func=np.expm1,
        )
        model.fit(X.iloc[:100], y[:100])

        scale = tree_ensemble_std(model, X.iloc[100:120])
        self.assertEqual(scale.shape, (20,))
        self.assertTrue(np.all(scale >= 0.0))

        artifact = calibrate_regression_uncertainty(
            model,
            X.iloc[100:120],
            y[100:120],
            method="tree_conformal",
            confidence=0.90,
        )
        out = predict_regression_with_uncertainty(
            model,
            X.iloc[120:],
            artifact,
        )
        self.assertEqual(len(out), 20)
        self.assertTrue(np.all(out["interval_width"] >= 0.0))


if __name__ == "__main__":
    unittest.main()
