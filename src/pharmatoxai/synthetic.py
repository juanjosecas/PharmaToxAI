from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from sklearn.datasets import make_classification, make_regressionm sklearn.preprocessing import MinMaxScaler


def generate_synthetic_qsar_dataset(
    n_samples: int = 500,
    n_continuous: int = 10,
    n_binary: int = 5,
    problem_type: str = "classification",
    n_classes: int = 2,
    imbalance_ratio: float | None = None,
    random_state: int | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Generate a synthetic QSAR dataset with continuous and binary features.

    Parameters
    ----------
    n_samples : int
        Number of samples to generate. Default: 500.
    n_continuous : int
        Number of continuous features (0-1 range). Default: 10.
    n_binary : int
        Number of binary features (0 or 1). Default: 5.
    problem_type : str
        "classification" or "regression". Default: "classification".
    n_classes : int
        Number of classes for classification. Ignored if problem_type="regression".
        Default: 2.
    imbalance_ratio : float or None
        For binary classification, ratio of majority to minority class.
        E.g., 3.0 means 3:1 imbalance. None for balanced. Default: None.
    random_state : int or None
        Random seed for reproducibility. Default: None.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        (X_df, y_series) with synthetic features and target variable.
        X_df columns: "LogP", "MW", "TPSA", "RotBonds", ... (continuous)
                      "Aromatic", "HBD", "HBA", ... (binary)
        y_series: "Activity" (classification) or "Property" (regression).

    Examples
    --------
    >>> X, y = generate_synthetic_qsar_dataset(n_samples=100, n_continuous=8, n_binary=3)
    >>> print(X.shape, y.shape)
    (100, 11) (100,)

    >>> X, y = generate_synthetic_qsar_dataset(
    ...     n_samples=200,
    ...     n_continuous=6,
    ...     n_binary=4,
    ...     problem_type="regression",
    ...     random_state=42
    ... )
    >>> print(y.min(), y.max())
    """
    if problem_type not in ("classification", "regression"):
        raise ValueError("problem_type must be 'classification' or 'regression'.")

    if n_continuous < 0 or n_binary < 0:
        raise ValueError("n_continuous and n_binary must be non-negative.")

    n_features = n_continuous + n_binary

    if problem_type == "classification":
        if imbalance_ratio is not None and n_classes == 2:
            # Use weights to create class imbalance
            # imbalance_ratio is majority:minority, e.g., 3.0 means 3:1
            minority_weight = 1.0
            majority_weight = imbalance_ratio
            weights = [majority_weight, minority_weight]
            weights = [w / sum(weights) for w in weights]
        else:
            weights = None

        X_raw, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=max(1, int(n_features * 0.7)),
            n_redundant=max(0, int(n_features * 0.2)),
            n_classes=n_classes,
            weights=weights,
            random_state=random_state,
        )
        target_name = "Activity"
    else:  # regression
        X_raw, y = make_regression(
            n_samples=n_samples,
            n_features=n_features,
            n_informative=max(1, int(n_features * 0.7)),
            random_state=random_state,
        )
        target_name = "Property"

    # Normalize continuous features to [0, 1]
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_scaled = scaler.fit_transform(X_raw)

    # Build feature names and DataFrame
    feature_names = []

    # Continuous features (realistic QSAR property names)
    continuous_names = [
        "LogP",
        "MW",
        "TPSA",
        "RotBonds",
        "HBD_count",
        "HBA_count",
        "Refractivity",
        "Density",
        "Polarizability",
        "SurfaceArea",
        "Flexibility",
        "Hydrophobicity",
        "ChargeDistribution",
        "VdWVolume",
        "ElectronicDensity",
    ]
    continuous_names = continuous_names[:n_continuous]
    feature_names.extend(continuous_names)

    # Binary features (presence of functional groups, etc.)
    binary_names = [
        "Aromatic",
        "HBD",
        "HBA",
        "Halogen",
        "Nitro",
        "Carboxylic",
        "Sulfonamide",
        "Ether",
        "Ketone",
        "Ester",
        "Amine",
        "Amide",
        "Cyclic",
        "Heterocyclic",
        "Hydroxyl",
    ]
    binary_names = binary_names[:n_binary]
    feature_names.extend(binary_names)

    # Extract continuous part, binarize binary part
    X_continuous = X_scaled[:, :n_continuous]
    X_binary = (X_scaled[:, n_continuous:] > 0.5).astype(int)

    # Combine
    X_combined = np.hstack([X_continuous, X_binary])

    # Create DataFrame
    X_df = pd.DataFrame(X_combined, columns=feature_names)

    # Create target Series
    y_series = pd.Series(y, name=target_name)

    return X_df, y_series


def generate_continuous_only(
    n_samples: int = 500,
    n_features: int = 10,
    problem_type: str = "classification",
    random_state: int | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Generate a synthetic QSAR dataset with only continuous features.

    Parameters
    ----------
    n_samples : int
        Number of samples. Default: 500.
    n_features : int
        Number of continuous features. Default: 10.
    problem_type : str
        "classification" or "regression". Default: "classification".
    random_state : int or None
        Random seed. Default: None.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        (X_df, y_series) with continuous features only.

    Examples
    --------
    >>> X, y = generate_continuous_only(n_samples=100, n_features=8)
    """
    return generate_synthetic_qsar_dataset(
        n_samples=n_samples,
        n_continuous=n_features,
        n_binary=0,
        problem_type=problem_type,
        random_state=random_state,
    )


def generate_binary_only(
    n_samples: int = 500,
    n_features: int = 10,
    problem_type: str = "classification",
    random_state: int | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Generate a synthetic QSAR dataset with only binary features.

    Parameters
    ----------
    n_samples : int
        Number of samples. Default: 500.
    n_features : int
        Number of binary features. Default: 10.
    problem_type : str
        "classification" or "regression". Default: "classification".
    random_state : int or None
        Random seed. Default: None.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        (X_df, y_series) with binary features only.

    Examples
    --------
    >>> X, y = generate_binary_only(n_samples=100, n_features=8)
    """
    return generate_synthetic_qsar_dataset(
        n_samples=n_samples,
        n_continuous=0,
        n_binary=n_features,
        problem_type=problem_type,
        random_state=random_state,
    )


def generate_correlated_features_dataset(
    n_samples: int = 500,
    n_features: int = 10,
    correlation: float = 0.7,
    random_state: int | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Generate regression dataset with correlated features (realistic QSAR).

    Parameters
    ----------
    n_samples : int
        Number of samples. Default: 500.
    n_features : int
        Number of features. Default: 10.
    correlation : float
        Correlation strength between features (0-1). Default: 0.7.
    random_state : int or None
        Random seed. Default: None.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        (X_df, y_series) with correlated features.

    Examples
    --------
    >>> X, y = generate_correlated_features_dataset(n_samples=100, n_features=8, correlation=0.8)
    """
    if random_state is not None:
        np.random.seed(random_state)

    # Create correlation matrix
    cov_matrix = np.ones((n_features, n_features)) * correlation
    np.fill_diagonal(cov_matrix, 1.0)

    # Generate correlated data
    X_raw = np.random.multivariate_normal(
        mean=np.zeros(n_features),
        cov=cov_matrix,
        size=n_samples,
    )

    # Scale to [0, 1]
    scaler = MinMaxScaler(feature_range=(0, 1))
    X_scaled = scaler.fit_transform(X_raw)

    # Target: linear combination of features
    y = X_scaled.sum(axis=1) + np.random.normal(0, 0.1, n_samples)

    feature_names = [f"Feature_{i}" for i in range(n_features)]
    X_df = pd.DataFrame(X_scaled, columns=feature_names)
    y_series = pd.Series(y, name="Target")

    return X_df, y_series


def generate_regression_dataset_with_outliers(
    n_samples: int = 500,
    n_features: int = 10,
    outlier_fraction: float = 0.05,
    outlier_magnitude: float = 5.0,
    random_state: int | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Generate regression dataset with controlled outliers.

    Parameters
    ----------
    n_samples : int
        Number of samples. Default: 500.
    n_features : int
        Number of features. Default: 10.
    outlier_fraction : float
        Fraction of samples to be outliers (0-1). Default: 0.05.
    outlier_magnitude : float
        Multiplier for outlier deviation. Default: 5.0.
    random_state : int or None
        Random seed. Default: None.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        (X_df, y_series) with outliers in target.

    Examples
    --------
    >>> X, y = generate_regression_dataset_with_outliers(n_samples=100, n_features=8, outlier_fraction=0.1)
    """
    X_df, y_series = generate_synthetic_qsar_dataset(
        n_samples=n_samples,
        n_continuous=n_features,
        n_binary=0,
        problem_type="regression",
        random_state=random_state,
    )

    # Add outliers
    n_outliers = max(1, int(n_samples * outlier_fraction))
    outlier_idx = np.random.choice(n_samples, n_outliers, replace=False)
    y_copy = y_series.copy()
    y_copy.iloc[outlier_idx] += outlier_magnitude * np.std(y_series)

    return X_df, y_copy


def generate_multioutput_dataset(
    n_samples: int = 500,
    n_features: int = 10,
    n_outputs: int = 2,
    random_state: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Generate dataset with multiple regression targets (e.g., LogP + TPSA).

    Parameters
    ----------
    n_samples : int
        Number of samples. Default: 500.
    n_features : int
        Number of features. Default: 10.
    n_outputs : int
        Number of target variables. Default: 2.
    random_state : int or None
        Random seed. Default: None.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        (X_df, y_df) where y_df has n_outputs columns.

    Examples
    --------
    >>> X, y = generate_multioutput_dataset(n_samples=100, n_features=8, n_outputs=3)
    """
    if random_state is not None:
        np.random.seed(random_state)

    X_df, _ = generate_synthetic_qsar_dataset(
        n_samples=n_samples,
        n_continuous=n_features,
        n_binary=0,
        problem_type="regression",
        random_state=random_state,
    )

    # Generate multiple targets with varying correlations to features
    y_dict = {}
    for i in range(n_outputs):
        weights = np.random.randn(n_features)
        target = (X_df.values @ weights) + np.random.normal(0, 0.1, n_samples)
        y_dict[f"Target_{i}"] = target

    y_df = pd.DataFrame(y_dict)
    return X_df, y_df


def generate_with_missing_values(
    n_samples: int = 500,
    n_features: int = 10,
    missing_fraction: float = 0.1,
    random_state: int | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Generate dataset with missing values (NaN) in features.

    Parameters
    ----------
    n_samples : int
        Number of samples. Default: 500.
    n_features : int
        Number of features. Default: 10.
    missing_fraction : float
        Fraction of values to be NaN (0-1). Default: 0.1.
    random_state : int or None
        Random seed. Default: None.

    Returns
    -------
    tuple[pd.DataFrame, pd.Series]
        (X_df, y_series) with NaN values in X.

    Examples
    --------
    >>> X, y = generate_with_missing_values(n_samples=100, n_features=8, missing_fraction=0.15)
    """
    X_df, y_series = generate_synthetic_qsar_dataset(
        n_samples=n_samples,
        n_continuous=n_features,
        n_binary=0,
        problem_type="regression",
        random_state=random_state,
    )

    if random_state is not None:
        np.random.seed(random_state)

    # Introduce missing values
    n_missing = int(n_samples * n_features * missing_fraction)
    missing_idx = np.random.choice(n_samples * n_features, n_missing, replace=False)
    X_copy = X_df.copy()
    X_flat = X_copy.values.flatten()
    X_flat[missing_idx] = np.nan
    X_copy.iloc[:, :] = X_flat.reshape(n_samples, n_features)

    return X_copy, y_series
