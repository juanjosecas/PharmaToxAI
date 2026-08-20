"""
Regression prediction-uncertainty helpers.

The functions in this module are post-hoc: they calibrate numerical prediction
intervals from held-out residuals without changing the fitted QSAR regressor.

Supported strategies:
- split conformal: one calibrated interval width for all predictions;
- binned residual: interval width depends on the predicted activity region;
- scaled conformal: interval width is proportional to an external/local scale,
  including the standard deviation across RandomForest/ExtraTrees members.

Applicability-domain assessment remains separate. Prediction intervals are only
calibrated under the distribution represented by the calibration data.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy import stats


UNCERTAINTY_ARTIFACT_FORMAT = "pharmatoxai.regression_uncertainty"
UNCERTAINTY_ARTIFACT_VERSION = 1


def _as_float_array(values) -> np.ndarray:
    return pd.to_numeric(
        pd.Series(np.asarray(values).ravel()),
        errors="coerce",
    ).to_numpy(dtype=float)


def _finite_pairs(y_true, y_pred) -> Tuple[np.ndarray, np.ndarray]:
    y_true_arr = _as_float_array(y_true)
    y_pred_arr = _as_float_array(y_pred)

    if len(y_true_arr) != len(y_pred_arr):
        raise ValueError("y_true and y_pred must have the same length.")

    mask = np.isfinite(y_true_arr) & np.isfinite(y_pred_arr)
    if not mask.any():
        raise ValueError("No finite y_true/y_pred pairs are available.")

    return y_true_arr[mask], y_pred_arr[mask]


def _finite_triplet(y_true, y_pred, scale) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    y_true_arr = _as_float_array(y_true)
    y_pred_arr = _as_float_array(y_pred)
    scale_arr = _as_float_array(scale)

    if not (len(y_true_arr) == len(y_pred_arr) == len(scale_arr)):
        raise ValueError("y_true, y_pred and scale must have the same length.")

    mask = (
        np.isfinite(y_true_arr)
        & np.isfinite(y_pred_arr)
        & np.isfinite(scale_arr)
    )
    if not mask.any():
        raise ValueError("No finite y_true/y_pred/scale rows are available.")

    return y_true_arr[mask], y_pred_arr[mask], scale_arr[mask]


def _validate_confidence(confidence: float) -> float:
    confidence = float(confidence)
    if not 0.0 < confidence < 1.0:
        raise ValueError("confidence must be between 0 and 1.")
    return confidence


def conformal_quantile(values, confidence: float = 0.90) -> float:
    """
    Finite-sample conformal quantile using the conservative order statistic.

    For n calibration scores and desired coverage 1-alpha:
        rank = ceil((n + 1) * (1 - alpha))
        q = rank-th smallest score
    """
    confidence = _validate_confidence(confidence)
    values = _as_float_array(values)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        raise ValueError("At least one finite calibration score is required.")

    n = len(values)
    rank = min(n, int(np.ceil((n + 1) * confidence)))
    return float(np.sort(values)[rank - 1])


def fit_split_conformal(
    y_true,
    y_pred,
    confidence: float = 0.90,
) -> Dict[str, Any]:
    """
    Calibrate a standard split-conformal regression interval.

    The calibration data must not be the same rows used to fit the final model.
    """
    confidence = _validate_confidence(confidence)
    y_true_arr, y_pred_arr = _finite_pairs(y_true, y_pred)

    abs_error = np.abs(y_true_arr - y_pred_arr)
    half_width = conformal_quantile(abs_error, confidence=confidence)

    return {
        "format": UNCERTAINTY_ARTIFACT_FORMAT,
        "version": UNCERTAINTY_ARTIFACT_VERSION,
        "method": "split_conformal",
        "confidence": confidence,
        "alpha": 1.0 - confidence,
        "n_calibration": int(len(abs_error)),
        "half_width": float(half_width),
        "calibration_mae": float(np.mean(abs_error)),
        "calibration_rmse": float(np.sqrt(np.mean((y_true_arr - y_pred_arr) ** 2))),
    }


def fit_binned_residual_uncertainty(
    y_true,
    y_pred,
    confidence: float = 0.90,
    n_bins: int = 8,
    bin_edges: Optional[Sequence[float]] = None,
    min_bin_size: int = 20,
) -> Dict[str, Any]:
    """
    Calibrate prediction-dependent empirical residual intervals.

    Bins are defined on y_pred, not y_true, because only the predicted value is
    available for a future compound. If bin_edges is omitted, quantile bins are
    used to keep calibration counts reasonably balanced.

    Each bin uses a conformal-style quantile of |residual|. Sparse bins fall
    back to the global calibration quantile.
    """
    confidence = _validate_confidence(confidence)
    y_true_arr, y_pred_arr = _finite_pairs(y_true, y_pred)

    if min_bin_size < 1:
        raise ValueError("min_bin_size must be >= 1.")

    abs_error = np.abs(y_true_arr - y_pred_arr)
    signed_error = y_true_arr - y_pred_arr
    global_half_width = conformal_quantile(abs_error, confidence=confidence)

    if bin_edges is None:
        if n_bins < 1:
            raise ValueError("n_bins must be >= 1.")
        edges = np.quantile(
            y_pred_arr,
            np.linspace(0.0, 1.0, int(n_bins) + 1),
        )
        edges = np.unique(edges.astype(float))
    else:
        edges = np.asarray(bin_edges, dtype=float)
        if edges.ndim != 1 or len(edges) < 2:
            raise ValueError("bin_edges must contain at least two values.")
        if not np.all(np.isfinite(edges)):
            raise ValueError("bin_edges must be finite.")
        if not np.all(np.diff(edges) > 0):
            raise ValueError("bin_edges must be strictly increasing.")

    if len(edges) < 2:
        # Constant predictions: keep one operational bin.
        value = float(y_pred_arr[0])
        eps = max(np.finfo(float).eps, abs(value) * 1e-12)
        edges = np.array([value - eps, value + eps], dtype=float)

    bin_index = np.searchsorted(edges[1:-1], y_pred_arr, side="right")
    n_effective_bins = len(edges) - 1

    bins = []
    for idx in range(n_effective_bins):
        mask = bin_index == idx
        n_local = int(mask.sum())
        fallback = n_local < min_bin_size

        if n_local > 0:
            local_abs_error = abs_error[mask]
            local_signed_error = signed_error[mask]
            local_half_width = (
                global_half_width
                if fallback
                else conformal_quantile(local_abs_error, confidence=confidence)
            )
            mae = float(np.mean(local_abs_error))
            rmse = float(np.sqrt(np.mean(local_signed_error ** 2)))
            bias = float(np.mean(local_signed_error))
        else:
            local_half_width = global_half_width
            mae = None
            rmse = None
            bias = None
            fallback = True

        bins.append(
            {
                "bin": int(idx),
                "prediction_lower": float(edges[idx]),
                "prediction_upper": float(edges[idx + 1]),
                "n": n_local,
                "half_width": float(local_half_width),
                "mae": mae,
                "rmse": rmse,
                "bias": bias,
                "fallback_global": bool(fallback),
            }
        )

    return {
        "format": UNCERTAINTY_ARTIFACT_FORMAT,
        "version": UNCERTAINTY_ARTIFACT_VERSION,
        "method": "binned_residual",
        "confidence": confidence,
        "alpha": 1.0 - confidence,
        "n_calibration": int(len(abs_error)),
        "binning_variable": "predicted_value",
        "binning": "manual" if bin_edges is not None else "prediction_quantiles",
        "bin_edges": [float(v) for v in edges],
        "min_bin_size": int(min_bin_size),
        "global_half_width": float(global_half_width),
        "bins": bins,
    }


def fit_scaled_conformal(
    y_true,
    y_pred,
    scale,
    confidence: float = 0.90,
    min_scale: float = 1e-8,
    scale_source: str = "external",
) -> Dict[str, Any]:
    """
    Calibrate a locally scaled conformal interval.

    Nonconformity score:
        |y_true - y_pred| / scale

    For a new sample:
        interval = y_pred +/- q * scale_new
    """
    confidence = _validate_confidence(confidence)
    if min_scale <= 0:
        raise ValueError("min_scale must be > 0.")

    y_true_arr, y_pred_arr, scale_arr = _finite_triplet(y_true, y_pred, scale)
    scale_arr = np.maximum(np.abs(scale_arr), float(min_scale))

    scores = np.abs(y_true_arr - y_pred_arr) / scale_arr
    q = conformal_quantile(scores, confidence=confidence)

    return {
        "format": UNCERTAINTY_ARTIFACT_FORMAT,
        "version": UNCERTAINTY_ARTIFACT_VERSION,
        "method": "scaled_conformal",
        "confidence": confidence,
        "alpha": 1.0 - confidence,
        "n_calibration": int(len(scores)),
        "q": float(q),
        "min_scale": float(min_scale),
        "scale_source": str(scale_source),
        "median_calibration_scale": float(np.median(scale_arr)),
        "mean_calibration_scale": float(np.mean(scale_arr)),
    }


def _validate_artifact(artifact: Dict[str, Any]) -> str:
    if not isinstance(artifact, dict):
        raise TypeError("artifact must be a dictionary.")
    if artifact.get("format") != UNCERTAINTY_ARTIFACT_FORMAT:
        raise ValueError("Not a PharmaToxAI regression uncertainty artifact.")

    method = artifact.get("method")
    if method not in {"split_conformal", "binned_residual", "scaled_conformal"}:
        raise ValueError(f"Unsupported uncertainty method: {method}")
    return method


def apply_regression_uncertainty(
    y_pred,
    artifact: Dict[str, Any],
    scale=None,
    index=None,
) -> pd.DataFrame:
    """
    Apply a calibrated uncertainty artifact to point predictions.
    """
    method = _validate_artifact(artifact)
    prediction = _as_float_array(y_pred)

    if not np.all(np.isfinite(prediction)):
        raise ValueError("y_pred contains NaN or infinite values.")

    if method == "split_conformal":
        uncertainty = np.full(
            len(prediction),
            float(artifact["half_width"]),
            dtype=float,
        )
        bin_index = None

    elif method == "binned_residual":
        edges = np.asarray(artifact["bin_edges"], dtype=float)
        bin_index = np.searchsorted(edges[1:-1], prediction, side="right")
        bin_half_width = np.asarray(
            [row["half_width"] for row in artifact["bins"]],
            dtype=float,
        )
        uncertainty = bin_half_width[bin_index]

    else:
        if scale is None:
            raise ValueError("scale is required for scaled_conformal.")
        scale_arr = _as_float_array(scale)
        if len(scale_arr) != len(prediction):
            raise ValueError("scale and y_pred must have the same length.")
        if not np.all(np.isfinite(scale_arr)):
            raise ValueError("scale contains NaN or infinite values.")

        scale_arr = np.maximum(
            np.abs(scale_arr),
            float(artifact.get("min_scale", 1e-8)),
        )
        uncertainty = float(artifact["q"]) * scale_arr
        bin_index = None

    result = pd.DataFrame(
        {
            "prediction": prediction,
            "lower": prediction - uncertainty,
            "upper": prediction + uncertainty,
            "uncertainty": uncertainty,
            "interval_width": 2.0 * uncertainty,
        },
        index=index,
    )
    result["confidence"] = float(artifact["confidence"])

    if bin_index is not None:
        result["uncertainty_bin"] = bin_index.astype(int)

    return result


def _unwrap_tree_ensemble(model: Any, X):
    """
    Return fitted RF/ExtraTrees estimator, transformed X and target transformer.
    """
    fitted = getattr(model, "best_estimator_", model)
    target_transformer = None

    if hasattr(fitted, "regressor_"):
        target_transformer = getattr(fitted, "transformer_", None)
        fitted = fitted.regressor_

    if hasattr(fitted, "steps"):
        pipeline = fitted
        estimator = pipeline.steps[-1][1]
        X_model = X
        for _, step in pipeline.steps[:-1]:
            X_model = step.transform(X_model)
    else:
        estimator = fitted
        X_model = X

    estimator_name = type(estimator).__name__
    supported = {
        "RandomForestRegressor",
        "ExtraTreesRegressor",
    }
    if estimator_name not in supported:
        raise ValueError(
            "tree_ensemble_std supports RandomForestRegressor and "
            "ExtraTreesRegressor only; "
            f"received {estimator_name}."
        )
    if not hasattr(estimator, "estimators_"):
        raise ValueError("The fitted estimator does not expose estimators_.")

    return estimator, X_model, target_transformer


def tree_ensemble_std(
    model: Any,
    X,
    ddof: int = 1,
) -> np.ndarray:
    """
    Standard deviation across fitted RF/ExtraTrees members in target units.

    This is a local instability scale, not a confidence interval by itself.
    Use it with fit_scaled_conformal() for a calibrated numerical interval.
    """
    estimator, X_model, target_transformer = _unwrap_tree_ensemble(model, X)

    member_predictions = []
    for member in estimator.estimators_:
        pred = np.asarray(member.predict(X_model), dtype=float).ravel()

        if target_transformer is not None:
            pred = np.asarray(
                target_transformer.inverse_transform(pred.reshape(-1, 1)),
                dtype=float,
            ).ravel()

        member_predictions.append(pred)

    member_predictions = np.asarray(member_predictions, dtype=float)
    if member_predictions.shape[0] < 2 and ddof > 0:
        raise ValueError("At least two ensemble members are required for ddof=1.")

    return np.std(member_predictions, axis=0, ddof=ddof)


def calibrate_regression_uncertainty(
    model: Any,
    X_cal,
    y_cal,
    method: str = "split_conformal",
    confidence: float = 0.90,
    *,
    n_bins: int = 8,
    bin_edges: Optional[Sequence[float]] = None,
    min_bin_size: int = 20,
    scale=None,
    min_scale: float = 1e-8,
) -> Dict[str, Any]:
    """
    High-level calibration helper for an already fitted regression model.

    X_cal/y_cal must be held out from final model fitting. Supported methods:
        split_conformal
        binned_residual
        scaled_conformal
        tree_conformal  (alias using RF/ExtraTrees member std as scale)
    """
    y_pred = np.asarray(model.predict(X_cal), dtype=float).ravel()
    method = str(method).lower()

    if method == "split_conformal":
        return fit_split_conformal(
            y_cal,
            y_pred,
            confidence=confidence,
        )

    if method in {"binned", "binned_residual"}:
        return fit_binned_residual_uncertainty(
            y_cal,
            y_pred,
            confidence=confidence,
            n_bins=n_bins,
            bin_edges=bin_edges,
            min_bin_size=min_bin_size,
        )

    if method in {"tree_conformal", "scaled_conformal"}:
        if scale is None:
            scale = tree_ensemble_std(model, X_cal)
            scale_source = "tree_ensemble_std"
        else:
            scale_source = "external"

        artifact = fit_scaled_conformal(
            y_cal,
            y_pred,
            scale=scale,
            confidence=confidence,
            min_scale=min_scale,
            scale_source=scale_source,
        )
        if method == "tree_conformal":
            artifact["method_alias"] = "tree_conformal"
        return artifact

    raise ValueError(
        "method must be 'split_conformal', 'binned_residual', "
        "'scaled_conformal', or 'tree_conformal'."
    )


def predict_regression_with_uncertainty(
    model: Any,
    X,
    artifact: Dict[str, Any],
    *,
    scale=None,
) -> pd.DataFrame:
    """
    Predict with a previously calibrated numerical uncertainty interval.
    """
    y_pred = np.asarray(model.predict(X), dtype=float).ravel()
    method = _validate_artifact(artifact)

    if method == "scaled_conformal" and scale is None:
        if artifact.get("scale_source") == "tree_ensemble_std":
            scale = tree_ensemble_std(model, X)
        else:
            raise ValueError(
                "This scaled_conformal artifact requires an external scale "
                "for the new samples."
            )

    index = X.index if isinstance(X, pd.DataFrame) else None
    return apply_regression_uncertainty(
        y_pred,
        artifact,
        scale=scale,
        index=index,
    )


def evaluate_prediction_intervals(
    y_true,
    y_pred,
    lower,
    upper,
    nominal_confidence: Optional[float] = None,
) -> Dict[str, float]:
    """
    Evaluate calibration and efficiency of regression prediction intervals.
    """
    y_true_arr = _as_float_array(y_true)
    y_pred_arr = _as_float_array(y_pred)
    lower_arr = _as_float_array(lower)
    upper_arr = _as_float_array(upper)

    if not (
        len(y_true_arr)
        == len(y_pred_arr)
        == len(lower_arr)
        == len(upper_arr)
    ):
        raise ValueError("All interval arrays must have the same length.")

    mask = (
        np.isfinite(y_true_arr)
        & np.isfinite(y_pred_arr)
        & np.isfinite(lower_arr)
        & np.isfinite(upper_arr)
    )
    if not mask.any():
        raise ValueError("No finite interval rows are available.")

    y_true_arr = y_true_arr[mask]
    y_pred_arr = y_pred_arr[mask]
    lower_arr = lower_arr[mask]
    upper_arr = upper_arr[mask]

    if np.any(upper_arr < lower_arr):
        raise ValueError("upper must be >= lower for every sample.")

    covered = (y_true_arr >= lower_arr) & (y_true_arr <= upper_arr)
    width = upper_arr - lower_arr
    abs_error = np.abs(y_true_arr - y_pred_arr)

    if len(width) >= 2 and np.ptp(width) > 0 and np.ptp(abs_error) > 0:
        spearman = float(stats.spearmanr(width, abs_error).statistic)
    else:
        spearman = float("nan")

    result = {
        "n": int(len(y_true_arr)),
        "empirical_coverage": float(np.mean(covered)),
        "mean_interval_width": float(np.mean(width)),
        "median_interval_width": float(np.median(width)),
        "mean_uncertainty": float(np.mean(width) / 2.0),
        "mae": float(np.mean(abs_error)),
        "rmse": float(np.sqrt(np.mean((y_true_arr - y_pred_arr) ** 2))),
        "spearman_width_abs_error": spearman,
    }

    if nominal_confidence is not None:
        nominal_confidence = _validate_confidence(nominal_confidence)
        result["nominal_confidence"] = float(nominal_confidence)
        result["coverage_error"] = float(
            result["empirical_coverage"] - nominal_confidence
        )

    return result


def prediction_interval_calibration_table(
    y_true,
    y_pred,
    lower,
    upper,
    n_bins: int = 8,
) -> pd.DataFrame:
    """
    Audit interval behavior by predicted-activity region.
    """
    if n_bins < 1:
        raise ValueError("n_bins must be >= 1.")

    y_true_arr = _as_float_array(y_true)
    y_pred_arr = _as_float_array(y_pred)
    lower_arr = _as_float_array(lower)
    upper_arr = _as_float_array(upper)

    if not (
        len(y_true_arr)
        == len(y_pred_arr)
        == len(lower_arr)
        == len(upper_arr)
    ):
        raise ValueError("All interval arrays must have the same length.")

    mask = (
        np.isfinite(y_true_arr)
        & np.isfinite(y_pred_arr)
        & np.isfinite(lower_arr)
        & np.isfinite(upper_arr)
    )
    y_true_arr = y_true_arr[mask]
    y_pred_arr = y_pred_arr[mask]
    lower_arr = lower_arr[mask]
    upper_arr = upper_arr[mask]

    if len(y_true_arr) == 0:
        raise ValueError("No finite interval rows are available.")

    edges = np.unique(
        np.quantile(
            y_pred_arr,
            np.linspace(0.0, 1.0, int(n_bins) + 1),
        )
    )
    if len(edges) < 2:
        value = float(y_pred_arr[0])
        eps = max(np.finfo(float).eps, abs(value) * 1e-12)
        edges = np.array([value - eps, value + eps], dtype=float)

    bin_index = np.searchsorted(edges[1:-1], y_pred_arr, side="right")

    rows = []
    for idx in range(len(edges) - 1):
        local = bin_index == idx
        if not local.any():
            continue

        residual = y_true_arr[local] - y_pred_arr[local]
        width = upper_arr[local] - lower_arr[local]
        covered = (
            (y_true_arr[local] >= lower_arr[local])
            & (y_true_arr[local] <= upper_arr[local])
        )

        rows.append(
            {
                "bin": int(idx),
                "prediction_lower": float(edges[idx]),
                "prediction_upper": float(edges[idx + 1]),
                "n": int(local.sum()),
                "coverage": float(np.mean(covered)),
                "mean_interval_width": float(np.mean(width)),
                "mae": float(np.mean(np.abs(residual))),
                "rmse": float(np.sqrt(np.mean(residual ** 2))),
                "bias": float(np.mean(residual)),
            }
        )

    return pd.DataFrame(rows)
