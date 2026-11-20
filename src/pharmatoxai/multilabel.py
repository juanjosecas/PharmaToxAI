"""Multilabel QSAR classification using existing PharmaToxAI estimators.

Each endpoint is an independent binary target (0/1). Preprocessing is fitted
inside each CV fold; external test data must remain untouched during tuning.
"""
from __future__ import annotations

import time
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    make_scorer, accuracy_score, average_precision_score, f1_score, hamming_loss,
    jaccard_score, precision_score, recall_score, roc_auc_score,
    matthews_corrcoef, balanced_accuracy_score, brier_score_loss,
)
from sklearn.model_selection import KFold, GroupKFold, RandomizedSearchCV, cross_validate
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from pharmatoxai.training import (
    _get_classification_param_grid, _make_classifier,
    _needs_scaling_classification,
)


def _validate_targets(y, *, require_variation=False):
    y = pd.DataFrame(y).copy()
    if y.shape[1] < 2:
        raise ValueError("Multilabel classification requires at least two target columns.")
    if y.columns.has_duplicates:
        raise ValueError("Target column names must be unique.")
    if y.isna().any().any():
        raise ValueError("Missing target values are not supported; curate targets before training.")
    if not y.isin([0, 1, False, True]).all().all():
        raise ValueError("Every multilabel target must contain binary values 0/1.")
    y = y.astype(int)
    if require_variation and (y.nunique() < 2).any():
        raise ValueError("Every training endpoint must contain both 0 and 1.")
    return y


def evaluate_multilabel_model(model, X, y, *, threshold=0.5):
    """Evaluate an untouched holdout; undefined per-label AUC/AP are NaN.

    ROC-AUC requires both classes in the evaluated label. Average precision
    requires at least one positive. Undefined scores are excluded from macro
    means, and reported as NaN rather than misleading zeros.
    """
    y = _validate_targets(y)
    thresholds = np.asarray(threshold, dtype=float)
    if thresholds.ndim > 1 or (thresholds.ndim == 1 and thresholds.size != y.shape[1]):
        raise ValueError("threshold must be scalar or one value per label.")
    if not np.isfinite(thresholds).all() or ((thresholds < 0) | (thresholds > 1)).any():
        raise ValueError("threshold values must be finite and between 0 and 1.")
    names = list(y.columns)
    if hasattr(model, "target_columns_") and names != list(model.target_columns_):
        raise ValueError("Target column order differs from the fitted model.")
    true = y.to_numpy(dtype=int)
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X), dtype=float)
        if proba.shape != true.shape:
            raise ValueError("predict_proba must return (n_samples, n_labels).")
        pred = (proba >= thresholds).astype(int)
    else:
        proba = None
        pred = np.asarray(model.predict(X), dtype=int)
    if pred.shape != true.shape:
        raise ValueError("Predictions must have shape (n_samples, n_labels).")

    per_label = []
    for i, name in enumerate(names):
        yt, yp = true[:, i], pred[:, i]
        row = {
            "label": name, "support_positive": int(yt.sum()),
            "support_negative": int(len(yt) - yt.sum()),
            "precision": float(precision_score(yt, yp, zero_division=0)),
            "recall": float(recall_score(yt, yp, zero_division=0)),
            "f1": float(f1_score(yt, yp, zero_division=0)),
            "specificity": float(recall_score(1 - yt, 1 - yp, zero_division=0)),
            "balanced_accuracy": (
                float(balanced_accuracy_score(yt, yp)) if len(np.unique(yt)) == 2 else float("nan")
            ),
            "mcc": float(matthews_corrcoef(yt, yp)),
            "prevalence": float(np.mean(yt)),
            "roc_auc": float("nan"), "average_precision": float("nan"),
            "brier_score": float("nan"),
        }
        if proba is not None:
            row["brier_score"] = float(brier_score_loss(yt, proba[:, i]))
            if len(np.unique(yt)) == 2:
                row["roc_auc"] = float(roc_auc_score(yt, proba[:, i]))
            if yt.sum() > 0:
                row["average_precision"] = float(average_precision_score(yt, proba[:, i]))
        per_label.append(row)

    metrics = {
        "subset_accuracy": float(accuracy_score(true, pred)),
        "hamming_loss": float(hamming_loss(true, pred)),
        "precision_micro": float(precision_score(true, pred, average="micro", zero_division=0)),
        "precision_macro": float(precision_score(true, pred, average="macro", zero_division=0)),
        "recall_micro": float(recall_score(true, pred, average="micro", zero_division=0)),
        "recall_macro": float(recall_score(true, pred, average="macro", zero_division=0)),
        "f1_micro": float(f1_score(true, pred, average="micro", zero_division=0)),
        "f1_macro": float(f1_score(true, pred, average="macro", zero_division=0)),
        "f1_samples": float(f1_score(true, pred, average="samples", zero_division=0)),
        "jaccard_samples": float(jaccard_score(true, pred, average="samples", zero_division=0)),
        "label_cardinality": float(np.mean(true.sum(axis=1))),
        "roc_auc_macro": float("nan"),
        "average_precision_macro": float("nan"),
        "average_precision_micro": float("nan"),
    }
    if proba is not None:
        for key in ("roc_auc", "average_precision"):
            defined = [r[key] for r in per_label if np.isfinite(r[key])]
            if defined:
                metrics[key + "_macro"] = float(np.mean(defined))
        if true.sum() > 0:
            metrics["average_precision_micro"] = float(
                average_precision_score(true, proba, average="micro")
            )
    return {"metrics": metrics, "per_label": pd.DataFrame(per_label).set_index("label"),
            "predictions": pd.DataFrame(pred, columns=names, index=y.index),
            "probabilities": None if proba is None else pd.DataFrame(proba, columns=names, index=y.index)}


def train_qsar_multilabel(
    X: pd.DataFrame,
    y: pd.DataFrame,
    model_type: str = "random_forest",
    *,
    tune: bool = False,
    cv: int = 5,
    scoring: str = "f1_micro",
    n_jobs: int = 1,
    random_state: int = 42,
    impute_nan: str | None = "median",
    variance_threshold: float = 0.0,
    regularization_strength: float | None = None,
    groups=None,
    n_iter: int = 20,
):
    """Train independent binary classifiers with fold-safe preprocessing.

    Returns the fitted pipeline, CV summary/details, resubstitution performance
    and metadata. Supported model names are those from _make_classifier.
    Tuning uses the existing per-estimator hyperparameter grids.
    """
    if not isinstance(X, pd.DataFrame) or X.empty or X.columns.has_duplicates:
        raise ValueError("X must be a nonempty DataFrame with unique columns.")
    if not X.index.equals(pd.DataFrame(y).index):
        raise ValueError("X and y must have matching ordered indices.")
    y = _validate_targets(y, require_variation=True)
    if not (isinstance(cv, int) and cv >= 2 and cv <= len(y)):
        raise ValueError("cv must be an integer between 2 and n_samples.")
    if impute_nan not in ("median", "mean", None):
        raise ValueError("impute_nan must be 'median', 'mean', or None.")
    if scoring not in ("f1_micro", "f1_macro", "accuracy", "jaccard_samples"):
        raise ValueError("Unsupported multilabel scoring.")
    if not isinstance(n_iter, int) or n_iter < 1:
        raise ValueError("n_iter must be a positive integer.")
    if variance_threshold < 0:
        raise ValueError("variance_threshold must be non-negative.")
    # Each CV validation fold needs positives and negatives for meaningful per-label assessment.
    rare = y.apply(lambda col: min(int(col.sum()), int((1 - col).sum())))
    if (rare < cv).any():
        raise ValueError(f"Each label needs >= cv positives and negatives: {rare.to_dict()}")

    start = time.perf_counter()
    steps = []
    if impute_nan:
        steps.append(("imputer", SimpleImputer(strategy=impute_nan, keep_empty_features=True)))
    steps.append(("variance", VarianceThreshold(variance_threshold)))
    if _needs_scaling_classification(model_type):
        steps.append(("scaler", StandardScaler()))
    base = _make_classifier(model_type, random_state, n_jobs, regularization_strength)
    # Independent endpoint estimation; labels can co-occur in each compound.
    steps.append(("classifier", OneVsRestClassifier(base, n_jobs=1)))
    pipe = Pipeline(steps)
    if groups is not None:
        if not isinstance(groups, pd.Series):
            groups = pd.Series(groups, index=X.index)
        if not groups.index.equals(X.index) or groups.isna().any():
            raise ValueError("groups must align with X and contain no missing values.")
        if groups.nunique() < cv:
            raise ValueError("At least cv distinct groups are required.")
        folds = GroupKFold(n_splits=cv)
    else:
        folds = KFold(n_splits=cv, shuffle=True, random_state=random_state)
    splits = list(folds.split(X, y, groups))
    for number, (train_idx, _) in enumerate(splits, 1):
        if (y.iloc[train_idx].nunique() < 2).any():
            raise ValueError(
                f"Fold {number}: training data lacks a class for at least one endpoint."
            )
    score_map = {
        "f1_micro": "f1_micro",
        "f1_macro": "f1_macro",
        "subset_accuracy": "accuracy",
        "precision_micro": "precision_micro",
        "recall_micro": "recall_micro",
        "jaccard_samples": "jaccard_samples",
        "hamming_loss": make_scorer(hamming_loss, greater_is_better=False),
    }
    if tune:
        grid = _get_classification_param_grid(model_type)
        if not grid:
            raise ValueError(f"No tuning grid available for {model_type}.")
        pipe = RandomizedSearchCV(
            pipe, {f"classifier__estimator__{key}": values for key, values in grid.items()},
            n_iter=n_iter, random_state=random_state, scoring=scoring, cv=splits,
            n_jobs=n_jobs, refit=True, error_score="raise",
        )
    pipe.fit(X, y.to_numpy())
    fitted = pipe.best_estimator_ if tune else pipe
    fitted.target_columns_ = list(y.columns)
    cv_details = cross_validate(
        fitted, X, y.to_numpy(), cv=splits, scoring=score_map, n_jobs=n_jobs,
        return_train_score=True, error_score="raise",
    )
    cv_summary = pd.DataFrame({
        "Metric": list(score_map),
        "Test_Mean": [float(np.mean(cv_details[f"test_{m}"])) for m in score_map],
        "Test_Std": [float(np.std(cv_details[f"test_{m}"])) for m in score_map],
        "Train_Mean": [float(np.mean(cv_details[f"train_{m}"])) for m in score_map],
    })
    return {
        "model": fitted, "task": "multilabel_classification", "model_type": model_type,
        "target_columns": list(y.columns), "input_features_required_by_pipeline": list(X.columns),
        "cv_summary": cv_summary, "cv_details": cv_details,
        "performance": evaluate_multilabel_model(fitted, X, y)["metrics"],
        "performance_scope": "training_resubstitution",
        "performance_warning": "Training performance is optimistic; use an untouched test set.",
        "tuning": {"used": tune, "best_params": pipe.best_params_ if tune else {},
                   "best_score": float(pipe.best_score_) if tune else None},
        "training": {"cv": cv, "cv_type": type(folds).__name__, "scoring": scoring, "random_state": random_state,
                     "training_time": time.perf_counter() - start,
                     "training_datetime": datetime.now().isoformat()},
    }


def optimize_multilabel_thresholds(model, X_validation, y_validation, *, metric="f1", grid=None):
    """Select endpoint thresholds on an independent validation set, never test.

    Returns a Series ordered by target; pass its values into
    evaluate_multilabel_model(..., threshold=thresholds.to_numpy()).
    """
    y = _validate_targets(y_validation)
    if not hasattr(model, "predict_proba"):
        raise ValueError("Model does not provide probabilities.")
    if hasattr(model, "target_columns_") and list(y.columns) != list(model.target_columns_):
        raise ValueError("Target column order differs from the fitted model.")
    if metric not in ("f1", "balanced_accuracy"):
        raise ValueError("metric must be 'f1' or 'balanced_accuracy'.")
    grid = np.asarray(np.linspace(0.05, 0.95, 19) if grid is None else grid, dtype=float)
    if (
        grid.ndim != 1 or grid.size == 0 or not np.isfinite(grid).all()
        or ((grid < 0) | (grid > 1)).any()
    ):
        raise ValueError("grid must be a nonempty vector of thresholds in [0, 1].")
    probabilities = np.asarray(model.predict_proba(X_validation))
    if probabilities.shape != y.shape:
        raise ValueError("predict_proba shape mismatch.")
    thresholds = {}
    for i, label in enumerate(y.columns):
        truth = y.iloc[:, i].to_numpy()
        if np.unique(truth).size < 2:
            raise ValueError(f"Validation endpoint {label!r} must contain both classes.")
        values = []
        for candidate in grid:
            pred = (probabilities[:, i] >= candidate).astype(int)
            if metric == "f1":
                values.append(f1_score(truth, pred, zero_division=0))
            else:
                values.append(balanced_accuracy_score(truth, pred))
        best = np.flatnonzero(np.isclose(values, max(values)))
        ix = best[np.argmin(np.abs(grid[best] - 0.5))]
        thresholds[label] = float(grid[ix])
    return pd.Series(thresholds, name="threshold")
