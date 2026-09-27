# Regression Uncertainty

`pharmatoxai.uncertainty` provides lightweight regression-uncertainty tools that work with fitted estimators exposing `predict()`. The calibration set must be held out from final model fitting.

## Split conformal

Use a held-out calibration set to estimate a global prediction interval.

```python
from pharmatoxai.uncertainty import (
    calibrate_regression_uncertainty,
    predict_regression_with_uncertainty,
)

artifact = calibrate_regression_uncertainty(
    model,
    X_cal,
    y_cal,
    method="split_conformal",
    confidence=0.90,
)

intervals = predict_regression_with_uncertainty(
    model,
    X_new,
    artifact,
)

print(intervals[["prediction", "lower", "upper"]])
```

The returned artifact is a plain dictionary and can be stored with the rest of the experiment metadata.

## Binned residual uncertainty

This allows interval width to vary by predicted-value region.

```python
artifact = calibrate_regression_uncertainty(
    model,
    X_cal,
    y_cal,
    method="binned_residual",
    confidence=0.90,
    n_bins=6,
    min_bin_size=15,
)

intervals = predict_regression_with_uncertainty(model, X_new, artifact)
```

Sparse bins automatically fall back to the global calibration quantile.

## Scaled conformal

If an external local uncertainty scale is available:

```python
from pharmatoxai.uncertainty import fit_scaled_conformal

artifact = fit_scaled_conformal(
    y_true=y_cal,
    y_pred=model.predict(X_cal),
    scale=local_scale_cal,
    confidence=0.90,
)
```

For new samples, pass the corresponding scale to `predict_regression_with_uncertainty(..., scale=...)`.

## Random-forest / ExtraTrees local scale

`tree_ensemble_std()` calculates the standard deviation across fitted tree members. It can be used directly through the `tree_conformal` alias:

```python
artifact = calibrate_regression_uncertainty(
    model,
    X_cal,
    y_cal,
    method="tree_conformal",
    confidence=0.90,
)

intervals = predict_regression_with_uncertainty(model, X_new, artifact)
```

This route currently supports `RandomForestRegressor` and `ExtraTreesRegressor`.

## Lower-level functions

```python
from pharmatoxai.uncertainty import (
    conformal_quantile,
    fit_split_conformal,
    fit_binned_residual_uncertainty,
    fit_scaled_conformal,
    apply_regression_uncertainty,
    tree_ensemble_std,
)
```

Use these when predictions or local scales have already been computed outside the high-level helper.

## Interval evaluation

Evaluate empirical coverage and interval efficiency:

```python
from pharmatoxai.uncertainty import evaluate_prediction_intervals

metrics = evaluate_prediction_intervals(
    y_true=y_test,
    y_pred=intervals["prediction"],
    lower=intervals["lower"],
    upper=intervals["upper"],
    nominal_confidence=0.90,
)

print(metrics["empirical_coverage"])
print(metrics["mean_interval_width"])
```

Audit calibration by predicted-activity region:

```python
from pharmatoxai.uncertainty import prediction_interval_calibration_table

table = prediction_interval_calibration_table(
    y_true=y_test,
    y_pred=intervals["prediction"],
    lower=intervals["lower"],
    upper=intervals["upper"],
    n_bins=6,
)
```

## Important validation rule

Do not calibrate conformal intervals on the same rows used to fit the final model. Use a dedicated calibration split or another leakage-free calibration strategy.
