"""
Data augmentation utilities for exploratory QSAR/QSPR experiments.

Notes:
    - The module reuses existing PharmaToxAI loaders, featurizers, splitters,
      trainers, evaluators, and SHAP utilities.
    - `smogn` is treated as an optional dependency. If it is not installed,
      the module uses a deterministic sklearn-based fallback for regression
      augmentation.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Any, Iterable

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)

from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors

from pharmatoxai.data_io import load_data
from pharmatoxai.evaluation import (
    evaluate_model,
    explain_with_shap,
    explain_class_shap,
    evaluate_classification_model,
)
from pharmatoxai.splitting import split_dataset, stratified_split
from pharmatoxai.featurization import generate_fingerprints_dataframe
from pharmatoxai.training import train_qsar_classification, train_qsar_regression


def _to_dataframe(X: Any) -> pd.DataFrame:
    """
    Convert feature-like input into a pandas DataFrame copy.

    Parameters:
        X: Feature input as DataFrame, Series, or array-like object.

    Returns:
        DataFrame with copied or converted feature values.
    """
    if isinstance(X, pd.DataFrame):
        return X.copy()

    if isinstance(X, pd.Series):
        return X.to_frame()

    return pd.DataFrame(np.asarray(X))


def _to_series(y: Any, name: str = "target") -> pd.Series:
    """
    Convert target-like input into a pandas Series copy.

    Parameters:
        y: Target input as Series or array-like object.
        name: Name assigned when creating a new Series.

    Returns:
        Series copy from input data, or None when y is None.
    """
    if y is None:
        return None
    if isinstance(y, pd.Series):
        return y.copy()
    return pd.Series(np.asarray(y), name=name)


def _find_smiles_column(df: pd.DataFrame) -> str | None:
    """
    Return the first column whose name contains 'smiles' (case-insensitive).

    Parameters:
        df: DataFrame to inspect for a SMILES-like column name.

    Returns:
        Column name if found, otherwise None.
    """
    smiles_columns = [col for col in df.columns if "smiles" in col.lower()]
    if not smiles_columns:
        return None
    return smiles_columns[0]


def _detect_input_type(X: Any) -> str:
    """
    Detect whether input resembles SMILES data or numeric descriptors.

    Parameters:
        X: Input data to classify as SMILES-like or descriptor-like.

    Returns:
        "smiles" when input appears to contain SMILES, otherwise "descriptors".
    """
    if isinstance(X, pd.DataFrame):
        if _find_smiles_column(X) is not None:
            return "smiles"
        return "descriptors"

    if isinstance(X, pd.Series):
        if X.dtype == object:
            return "smiles"
        return "descriptors"

    if isinstance(X, list) and X and isinstance(X[0], str):
        return "smiles"

    return "descriptors"


def _infer_task_type(y: pd.Series, default_task: str = "regression") -> str:
    """
    Infer task type from target values, defaulting to regression.

    Parameters:
        y: Target series used for task inference.
        default_task: Fallback task when y is None.

    Returns:
        "classification" or "regression" based on target characteristics.
    """
    if y is None:
        return default_task
    if not pd.api.types.is_numeric_dtype(y):
        return "classification"
    if y.nunique(dropna=True) <= 10:
        return "classification"
    return "regression"


def _extract_feature_matrix(df: pd.DataFrame, target_col: str) -> tuple[pd.DataFrame, pd.Series]:
    """
    Extract numeric descriptor features and target vector from a DataFrame.

    Parameters:
        df: DataFrame containing descriptors and target column.
        target_col: Name of the target column.

    Returns:
        Tuple with numeric feature DataFrame and target Series.
    """
    if target_col not in df.columns:
        raise ValueError(f"target_col '{target_col}' not found in dataset columns.")

    y = df[target_col].copy()
    numeric_columns = df.drop(columns=[target_col]).select_dtypes(include=[np.number]).columns

    if len(numeric_columns) == 0:
        raise ValueError("No numeric descriptor columns found for model training.")

    X = df[numeric_columns].copy()
    return X, y


def augment_smiles_randomization(smiles_list: Iterable[str], n_aug: int = 10) -> list[str]:
    """
    Expand a SMILES list by randomizing each molecular string with RDKit.

    Parameters:
        smiles_list: Iterable of SMILES strings to augment.
        n_aug: Number of randomized SMILES generated per original SMILES.

    Returns:
        Expanded SMILES list containing originals and randomized variants.
    """
    from rdkit import Chem

    if n_aug < 1:
        raise ValueError("n_aug must be at least 1.")

    augmented_smiles = []
    for index, smiles in enumerate(smiles_list):
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            raise ValueError(f"Invalid SMILES at index {index}: {smiles}")

        augmented_smiles.append(Chem.MolToSmiles(molecule, canonical=True))
        for _ in range(n_aug):
            randomized_smiles = Chem.MolToSmiles(molecule, canonical=False, doRandom=True)
            augmented_smiles.append(randomized_smiles)

    return augmented_smiles


def augment_descriptors_noise(
    X: Any,
    y: Any = None,
    sigma: float = 0.01,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """
    Add Gaussian noise to descriptor features and optionally to numeric labels.

    Parameters:
        X: Descriptor matrix to perturb.
        y: Optional target vector to perturb with Gaussian noise.
        sigma: Standard deviation of Gaussian noise.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple with noisy feature matrix and noisy target vector (or None).
    """
    if sigma < 0:
        raise ValueError("sigma must be non-negative.")

    X_df = _to_dataframe(X)
    rng = np.random.default_rng(random_state)
    noisy_values = X_df.to_numpy(dtype=float) + rng.normal(0.0, sigma, size=X_df.shape)
    X_noisy = pd.DataFrame(noisy_values, columns=X_df.columns)

    if y is None:
        return X_noisy, None

    y_series = _to_series(y)
    if not pd.api.types.is_numeric_dtype(y_series):
        raise ValueError("y must be numeric when applying label noise.")

    y_noisy = pd.Series(
        y_series.to_numpy(dtype=float) + rng.normal(0.0, sigma, size=len(y_series)),
        name=y_series.name,
    )
    return X_noisy, y_noisy


def augment_regression_smogn(
    X: Any,
    y: Any,
    enabled: bool = True,
    random_state: int = 42,
    quantile_low: float = 0.10,
    quantile_high: float = 0.90,
    k_neighbors: int = 5,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Apply SMOGN-style regression augmentation or a deterministic sklearn fallback.

    Parameters:
        X: Descriptor matrix.
        y: Regression targets.
        enabled: If False, returns original data without augmentation.
        random_state: Random seed for fallback synthetic generation.
        quantile_low: Lower quantile used to identify rare target regions.
        quantile_high: Upper quantile used to identify rare target regions.
        k_neighbors: Number of neighbors for fallback interpolation.

    Returns:
        Tuple with augmented feature matrix and augmented target vector.
    """
    X_df = _to_dataframe(X)
    y_series = _to_series(y, name="target")

    if y_series is None:
        raise ValueError("y is required for regression SMOGN augmentation.")

    if len(X_df) != len(y_series):
        raise ValueError("X and y must have the same number of rows.")

    if not enabled:
        return X_df.reset_index(drop=True), y_series.reset_index(drop=True)

    try:
        import smogn  # type: ignore

        data = X_df.copy()
        data["__target__"] = y_series.values
        sampled = smogn.smoter(data=data, y="__target__")
        X_aug = sampled.drop(columns="__target__").reset_index(drop=True)
        y_aug = sampled["__target__"].reset_index(drop=True)
        return X_aug, y_aug
    except ImportError:
        pass

    if not pd.api.types.is_numeric_dtype(y_series):
        raise ValueError("Fallback SMOGN requires numeric regression targets.")

    low_value = y_series.quantile(quantile_low)
    high_value = y_series.quantile(quantile_high)
    rare_mask = (y_series <= low_value) | (y_series >= high_value)

    X_rare = X_df.loc[rare_mask]
    y_rare = y_series.loc[rare_mask]

    if len(X_rare) < 2:
        return X_df.reset_index(drop=True), y_series.reset_index(drop=True)

    rng = np.random.default_rng(random_state)
    neighbors = min(k_neighbors, len(X_rare))
    nn = NearestNeighbors(n_neighbors=neighbors)
    nn.fit(X_rare.to_numpy(dtype=float))
    neighbor_matrix = nn.kneighbors(return_distance=False)

    synthetic_features = []
    synthetic_targets = []
    rare_values = X_rare.to_numpy(dtype=float)
    rare_targets = y_rare.to_numpy(dtype=float)
    feature_std = np.std(rare_values, axis=0)
    feature_noise_scale = np.where(feature_std == 0.0, 1e-6, feature_std * 0.01)

    for _ in range(len(X_rare)):
        row_index = int(rng.integers(0, len(X_rare)))
        choices = neighbor_matrix[row_index]
        neighbor_index = int(choices[int(rng.integers(0, len(choices)))])
        alpha = float(rng.random())

        x_base = rare_values[row_index]
        x_neighbor = rare_values[neighbor_index]
        synthetic_x = x_base + alpha * (x_neighbor - x_base)
        synthetic_x = synthetic_x + rng.normal(0.0, feature_noise_scale)

        y_base = rare_targets[row_index]
        y_neighbor = rare_targets[neighbor_index]
        synthetic_y = y_base + alpha * (y_neighbor - y_base)

        synthetic_features.append(synthetic_x)
        synthetic_targets.append(synthetic_y)

    X_syn = pd.DataFrame(synthetic_features, columns=X_df.columns)
    y_syn = pd.Series(synthetic_targets, name=y_series.name)

    X_augmented = pd.concat([X_df.reset_index(drop=True), X_syn], ignore_index=True)
    y_augmented = pd.concat([y_series.reset_index(drop=True), y_syn], ignore_index=True)
    return X_augmented, y_augmented


def augment_gmm_sampling(
    X: Any,
    y: Any,
    n_samples: int,
    n_components: int = 5,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Fit a Gaussian Mixture Model and append synthetic descriptor-target samples.

    Parameters:
        X: Descriptor matrix.
        y: Target vector.
        n_samples: Number of synthetic samples to generate.
        n_components: Number of Gaussian mixture components.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple with augmented descriptor matrix and augmented target vector.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be at least 1.")

    X_df = _to_dataframe(X)
    y_series = _to_series(y, name="target")

    if y_series is None:
        raise ValueError("y is required for GMM augmentation.")
    if len(X_df) != len(y_series):
        raise ValueError("X and y must have the same number of rows.")

    combined = np.column_stack(
        [X_df.to_numpy(dtype=float), y_series.to_numpy(dtype=float).reshape(-1, 1)]
    )

    component_count = min(max(1, n_components), len(combined))
    gmm = GaussianMixture(n_components=component_count, random_state=random_state)
    gmm.fit(combined)

    synthetic, _ = gmm.sample(n_samples)
    n_features = X_df.shape[1]
    X_syn = pd.DataFrame(synthetic[:, :n_features], columns=X_df.columns)
    y_syn = pd.Series(synthetic[:, n_features], name=y_series.name)

    X_augmented = pd.concat([X_df.reset_index(drop=True), X_syn], ignore_index=True)
    y_augmented = pd.concat([y_series.reset_index(drop=True), y_syn], ignore_index=True)
    return X_augmented, y_augmented


def apply_augmentation(X: Any, y: Any, config: dict[str, Any]) -> tuple[Any, Any]:
    """
    Apply a selected augmentation method to SMILES or descriptor data.

    Parameters:
        X: Input data, either SMILES-like input or descriptor matrix.
        y: Target vector associated with X.
        config: Augmentation configuration dictionary:
            - method: "smiles" | "noise" | "smogn" | "gmm" | None
            - params: dict with method-specific arguments
            - enabled: optional boolean flag to disable augmentation

    Returns:
        Tuple `(X_aug, y_aug)` after augmentation, or original data when disabled.
    """
    if config is None:
        return X, y

    method = config.get("method")
    params = config.get("params", {})
    enabled = config.get("enabled", True)

    if method is None or not enabled:
        print("[augmentation] method=None or disabled; using original data.")
        return X, y

    input_type = _detect_input_type(X)
    before_size = len(X) if hasattr(X, "__len__") else None
    print(f"[augmentation] method={method} | input_type={input_type}")
    print(f"[augmentation] size before: {before_size}")

    if method == "smiles":
        n_aug = int(params.get("n_aug", 10))

        if isinstance(X, pd.DataFrame):
            smiles_column = _find_smiles_column(X)
            if smiles_column is None:
                raise ValueError("SMILES augmentation requires a DataFrame with a SMILES column.")

            augmented_rows = []
            repeats = []
            for _, row in X.iterrows():
                randomized = augment_smiles_randomization([row[smiles_column]], n_aug=n_aug)
                repeats.append(len(randomized))
                for smiles in randomized:
                    row_copy = row.copy()
                    row_copy[smiles_column] = smiles
                    augmented_rows.append(row_copy)
            X_aug = pd.DataFrame(augmented_rows).reset_index(drop=True)
        else:
            smiles_values = list(X)
            X_aug = augment_smiles_randomization(smiles_values, n_aug=n_aug)
            repeats = [n_aug + 1] * len(smiles_values)

        if y is None:
            y_aug = None
        else:
            y_series = _to_series(y)
            repeated_values = np.repeat(y_series.to_numpy(), repeats)
            y_aug = pd.Series(repeated_values, name=y_series.name)

    elif method == "noise":
        X_aug, y_aug = augment_descriptors_noise(X, y, **params)

    elif method == "smogn":
        X_aug, y_aug = augment_regression_smogn(X, y, **params)

    elif method == "gmm":
        if "n_samples" not in params:
            raise ValueError("GMM augmentation requires params['n_samples'].")
        X_aug, y_aug = augment_gmm_sampling(X, y, **params)

    else:
        raise ValueError(f"Unknown augmentation method: {method}")

    after_size = len(X_aug) if hasattr(X_aug, "__len__") else None
    print(f"[augmentation] size after: {after_size}")
    return X_aug, y_aug


def run_augmentation_experiment(dataset: Any, model: Any, config: dict[str, Any]) -> dict[str, Any]:
    """
    Run a baseline vs augmented experiment with existing PharmaToxAI APIs.

    Parameters:
        dataset: Input dataset as file path or DataFrame.
        model: Model specification as:
            - string model type, or
            - dict with keys: model_type, train_params, task
        config: Experiment configuration dictionary with optional keys:
            - target_col: target column name
            - smiles_col: SMILES column name
            - task: "regression" | "classification"
            - split: dict with test_size, random_state, n_bins, scaffold_col
            - method: "smiles" | "noise" | "smogn" | "gmm" | None
            - params: dict with augmentation parameters
            - enabled: boolean to enable/disable augmentation
            - compare_shap: boolean to compute SHAP for both models

    Returns:
        Dictionary with baseline and augmented metrics, models, and optional SHAP outputs.
    """
    if config is None:
        config = {}

    if isinstance(model, dict):
        model_type = model.get("model_type", "random_forest")
        train_params = model.get("train_params", {})
        task = model.get("task")
    else:
        model_type = str(model)
        train_params = {}
        task = None

    if isinstance(dataset, str):
        df = load_data(dataset)
    elif isinstance(dataset, pd.DataFrame):
        df = dataset.copy()
    else:
        raise ValueError("dataset must be a file path or a pandas DataFrame.")

    target_col = config.get("target_col", "Activity")
    if target_col not in df.columns:
        raise ValueError(f"target_col '{target_col}' was not found in the dataset.")

    smiles_col = config.get("smiles_col", _find_smiles_column(df))
    split_params = config.get("split", {})
    test_size = float(split_params.get("test_size", 0.2))
    random_state = int(split_params.get("random_state", 42))
    n_bins = int(split_params.get("n_bins", 10))
    compare_shap = bool(config.get("compare_shap", True))

    if task is None:
        task = _infer_task_type(df[target_col], default_task=config.get("task", "regression"))

    if task == "regression":
        train_idx, test_idx, train_df, test_df = stratified_split(
            df,
            target_col=target_col,
            test_size=test_size,
            n_bins=n_bins,
            random_state=random_state,
        )
    elif task == "classification":
        train_idx, test_idx, train_df, test_df = split_dataset(
            df,
            target_col=target_col,
            scaffold_col=split_params.get("scaffold_col", "Scaffold"),
            method="stratified",
            test_size=test_size,
            random_state=random_state,
            target_type="classification",
        )
    else:
        raise ValueError("task must be 'regression' or 'classification'.")

    print(f"[experiment] task={task} | model={model_type}")
    print(f"[experiment] train size={len(train_idx)} | test size={len(test_idx)}")

    augmentation_config = {
        "method": config.get("method"),
        "params": config.get("params") or {},
        "enabled": True if config.get("enabled") is None else bool(config.get("enabled")),
    }

    if augmentation_config["method"] == "smiles":
        if smiles_col is None or smiles_col not in train_df.columns:
            raise ValueError("SMILES augmentation requires a valid smiles_col in the dataset.")

        base_train_feat = generate_fingerprints_dataframe(train_df, smiles_col=smiles_col)
        base_test_feat = generate_fingerprints_dataframe(test_df, smiles_col=smiles_col)

        X_train, y_train = _extract_feature_matrix(base_train_feat, target_col)
        X_test, y_test = _extract_feature_matrix(base_test_feat, target_col)

        smiles_input = train_df[[smiles_col]].copy()
        y_input = train_df[target_col].copy()
        smiles_aug_df, y_aug = apply_augmentation(smiles_input, y_input, augmentation_config)

        smiles_aug_df = smiles_aug_df.reset_index(drop=True)
        smiles_aug_df[target_col] = y_aug.reset_index(drop=True)
        augmented_feat = generate_fingerprints_dataframe(smiles_aug_df, smiles_col=smiles_col)
        X_train_aug, y_train_aug = _extract_feature_matrix(augmented_feat, target_col)
    else:
        train_data = train_df.copy()
        test_data = test_df.copy()

        if smiles_col is not None and smiles_col in train_data.columns:
            train_data = generate_fingerprints_dataframe(train_data, smiles_col=smiles_col)
            test_data = generate_fingerprints_dataframe(test_data, smiles_col=smiles_col)

        X_train, y_train = _extract_feature_matrix(train_data, target_col)
        X_test, y_test = _extract_feature_matrix(test_data, target_col)
        X_train_aug, y_train_aug = apply_augmentation(X_train, y_train, augmentation_config)

        X_train_aug = _to_dataframe(X_train_aug)
        y_train_aug = _to_series(y_train_aug, name=y_train.name)

    if task == "regression":
        baseline_artifact = train_qsar_regression(
            X_train, y_train, model_type=model_type, random_state=random_state, **train_params
        )
        augmented_artifact = train_qsar_regression(
            X_train_aug, y_train_aug, model_type=model_type, random_state=random_state, **train_params
        )

        baseline_model = baseline_artifact["model"]
        augmented_model = augmented_artifact["model"]
        baseline_metrics = evaluate_model(baseline_model, X_test, y_test)
        augmented_metrics = evaluate_model(augmented_model, X_test, y_test)
    else:
        baseline_artifact = train_qsar_classification(
            X_train, y_train, model_type=model_type, random_state=random_state, **train_params
        )
        augmented_artifact = train_qsar_classification(
            X_train_aug, y_train_aug, model_type=model_type, random_state=random_state, **train_params
        )

        baseline_model = baseline_artifact["model"]
        augmented_model = augmented_artifact["model"]
        baseline_metrics, _, _ = evaluate_classification_model(
            baseline_model, X_test, y_test, show_confusion=False
        )
        augmented_metrics, _, _ = evaluate_classification_model(
            augmented_model, X_test, y_test, show_confusion=False
        )

    shap_results = {"baseline": None, "augmented": None}
    if compare_shap:
        if task == "regression":
            shap_results["baseline"] = explain_with_shap(
                baseline_model,
                X_train,
                X_test,
                feature_names=list(X_train.columns),
                plot_types=[],
            )
            shap_results["augmented"] = explain_with_shap(
                augmented_model,
                X_train_aug,
                X_test,
                feature_names=list(X_train_aug.columns),
                plot_types=[],
            )
        else:
            shap_results["baseline"] = explain_class_shap(
                baseline_model,
                X_train,
                X_test,
                plot_types=[],
            )
            shap_results["augmented"] = explain_class_shap(
                augmented_model,
                X_train_aug,
                X_test,
                plot_types=[],
            )

    return {
        "task": task,
        "model_type": model_type,
        "augmentation_method": augmentation_config["method"],
        "train_size_before": len(X_train),
        "train_size_after": len(X_train_aug),
        "test_size": len(X_test),
        "baseline": {
            "metrics": baseline_metrics,
            "artifact": baseline_artifact,
            "model": baseline_model,
        },
        "augmented": {
            "metrics": augmented_metrics,
            "artifact": augmented_artifact,
            "model": augmented_model,
        },
        "shap": shap_results,
    }
