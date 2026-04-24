"""Exploratory submodeling utilities for heterogeneous datasets."""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.mixture import GaussianMixture

from pharmatoxai.evaluation import explain_with_shap


ArrayLike = pd.DataFrame | np.ndarray
TargetLike = pd.Series | np.ndarray


def _to_frame(X: ArrayLike) -> pd.DataFrame:
    """Convert feature matrix to DataFrame."""
    if isinstance(X, pd.DataFrame):
        return X
    X_arr = np.asarray(X)
    return pd.DataFrame(X_arr, columns=[f"Feature_{i}" for i in range(X_arr.shape[1])])


def _to_series(y: TargetLike) -> pd.Series:
    """Convert target array to Series."""
    if isinstance(y, pd.Series):
        return y
    return pd.Series(np.asarray(y))


def _build_clusterer(
    n_clusters: int,
    cluster_method: str = "kmeans",
    random_state: int = 42,
):
    """Create a clustering estimator."""
    method = cluster_method.lower()
    if method == "kmeans":
        return KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    if method in {"gmm", "gaussian_mixture", "gaussianmixture"}:
        return GaussianMixture(n_components=n_clusters, random_state=random_state)
    raise ValueError(f"Unsupported cluster_method: {cluster_method}")


def train_cluster_models(
    X: ArrayLike,
    y: TargetLike,
    base_model: Any,
    n_clusters: int = 3,
    cluster_method: str = "kmeans",
    random_state: int = 42,
) -> Dict[str, Any]:
    """Cluster X and train one model per cluster."""
    X_df = _to_frame(X)
    y_sr = _to_series(y)

    cluster_model = _build_clusterer(
        n_clusters=n_clusters,
        cluster_method=cluster_method,
        random_state=random_state,
    )
    labels = cluster_model.fit_predict(X_df)

    models: Dict[int, Any] = {}
    for cluster_id in np.unique(labels):
        mask = labels == cluster_id
        model = clone(base_model)
        model.fit(X_df.loc[mask], y_sr.loc[mask])
        models[int(cluster_id)] = model

    return {
        "cluster_model": cluster_model,
        "models": models,
    }


def predict_cluster_models(
    X: ArrayLike,
    cluster_model: Any,
    models: Dict[int, Any],
) -> np.ndarray:
    """Assign clusters and predict with the corresponding submodel."""
    X_df = _to_frame(X)
    labels = cluster_model.predict(X_df)

    preds = np.zeros(len(X_df), dtype=float)
    for cluster_id in np.unique(labels):
        mask = labels == cluster_id
        model = models.get(int(cluster_id))
        if model is None:
            raise ValueError(f"No model available for cluster {cluster_id}")
        preds[mask] = model.predict(X_df.loc[mask])
    return preds


def split_by_residuals(
    model: Any,
    X: ArrayLike,
    y: TargetLike,
    n_groups: int = 3,
) -> np.ndarray:
    """Split samples into residual quantile groups."""
    X_df = _to_frame(X)
    y_sr = _to_series(y)

    y_pred = np.asarray(model.predict(X_df), dtype=float)
    residuals = y_sr.to_numpy(dtype=float) - y_pred

    groups = pd.qcut(residuals, q=n_groups, labels=False, duplicates="drop")
    return np.asarray(groups, dtype=int)


def train_residual_models(
    X: ArrayLike,
    y: TargetLike,
    groups: np.ndarray,
    base_model: Any,
) -> Dict[int, Any]:
    """Train one model per residual group."""
    X_df = _to_frame(X)
    y_sr = _to_series(y)
    groups_arr = np.asarray(groups)

    if len(groups_arr) != len(X_df):
        raise ValueError("groups length must match X and y length")

    models: Dict[int, Any] = {}
    for group_id in np.unique(groups_arr):
        mask = groups_arr == group_id
        model = clone(base_model)
        model.fit(X_df.loc[mask], y_sr.loc[mask])
        models[int(group_id)] = model

    return models


def train_moe(
    X: ArrayLike,
    y: TargetLike,
    base_model: Any,
    n_experts: int = 3,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train a lightweight mixture-of-experts with clustering pseudo-labels."""
    X_df = _to_frame(X)
    y_sr = _to_series(y)

    clusterer = KMeans(n_clusters=n_experts, random_state=random_state, n_init=10)
    expert_labels = clusterer.fit_predict(X_df)

    gating_model = LogisticRegression(
        random_state=random_state,
        max_iter=1000,
    )
    gating_model.fit(X_df, expert_labels)

    experts: Dict[int, Any] = {}
    for expert_id in np.unique(expert_labels):
        mask = expert_labels == expert_id
        expert = clone(base_model)
        expert.fit(X_df.loc[mask], y_sr.loc[mask])
        experts[int(expert_id)] = expert

    return {
        "cluster_model": clusterer,
        "gating_model": gating_model,
        "experts": experts,
    }


def predict_moe(
    X: ArrayLike,
    gating_model: Any,
    experts: Dict[int, Any],
) -> np.ndarray:
    """Predict using weighted routing when probabilities are available."""
    X_df = _to_frame(X)

    if hasattr(gating_model, "predict_proba"):
        proba = np.asarray(gating_model.predict_proba(X_df), dtype=float)
        class_ids = [int(c) for c in gating_model.classes_]
        preds = np.zeros(len(X_df), dtype=float)

        for idx, expert_id in enumerate(class_ids):
            expert = experts.get(expert_id)
            if expert is None:
                continue
            expert_pred = np.asarray(expert.predict(X_df), dtype=float)
            preds += proba[:, idx] * expert_pred
        return preds

    hard_labels = gating_model.predict(X_df)
    preds = np.zeros(len(X_df), dtype=float)
    for expert_id in np.unique(hard_labels):
        mask = hard_labels == expert_id
        expert = experts.get(int(expert_id))
        if expert is None:
            raise ValueError(f"No expert available for class {expert_id}")
        preds[mask] = expert.predict(X_df.loc[mask])
    return preds


def shap_per_submodel(models_dict: Dict[int, Any], X: ArrayLike) -> Dict[int, Any]:
    """Compute SHAP values for each submodel with existing SHAP utility."""
    X_df = _to_frame(X)
    shap_by_model: Dict[int, Any] = {}

    for model_id, model in models_dict.items():
        shap_result = explain_with_shap(
            model=model,
            X_train=X_df,
            X_test=X_df,
            plot_types=[],
            sample_size=min(100, len(X_df)),
        )
        shap_by_model[int(model_id)] = shap_result.get("shap_values")

    return shap_by_model


if __name__ == "__main__":
    from sklearn.ensemble import RandomForestRegressor

    rng = np.random.default_rng(42)
    X_demo = pd.DataFrame(rng.normal(size=(120, 10)))
    y_demo = pd.Series(X_demo.iloc[:, 0] * 2.0 - X_demo.iloc[:, 1] + rng.normal(scale=0.2, size=120))

    base = RandomForestRegressor(n_estimators=50, random_state=42)

    cluster_pack = train_cluster_models(X_demo, y_demo, base_model=base, n_clusters=3)
    cluster_pred = predict_cluster_models(X_demo, cluster_pack["cluster_model"], cluster_pack["models"])

    global_model = clone(base).fit(X_demo, y_demo)
    residual_groups = split_by_residuals(global_model, X_demo, y_demo, n_groups=3)
    residual_models = train_residual_models(X_demo, y_demo, residual_groups, base_model=base)

    moe_pack = train_moe(X_demo, y_demo, base_model=base, n_experts=3)
    moe_pred = predict_moe(X_demo, moe_pack["gating_model"], moe_pack["experts"])

    print("Cluster predictions shape:", cluster_pred.shape)
    print("Residual submodels:", sorted(residual_models.keys()))
    print("MoE predictions shape:", moe_pred.shape)
