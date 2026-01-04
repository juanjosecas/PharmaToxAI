"""
Descriptor preprocessing utilities for QSAR/QSPR modeling.

This module provides simple functions for cleaning numeric descriptor data.
No modeling, no feature engineering, no chemistry decisions.
"""

from typing import List, Tuple, Dict
import numpy as np
import pandas as pd


# removes custom columns
def remove_columns(X: pd.DataFrame, columns_to_remove: List[str]) -> pd.DataFrame:
    """
    Remove specified columns from the DataFrame.

    Args:
        X: Input DataFrame with numeric descriptors
        columns_to_remove: List of column names to remove
    Returns:
        DataFrame with specified columns removed

    Example:
        cleaned = remove_columns(X, ["MolWt", "LogP"])
    """
    X_clean = X.copy()
    X_clean = X_clean.drop(columns=columns_to_remove, errors="ignore")
    return X_clean


def remove_nan_inf(X: pd.DataFrame) -> pd.DataFrame:
    """
    Replace infinities with NaN and drop columns containing any NaN.

    Args:
        X: Input DataFrame with numeric descriptors

    Returns:
        DataFrame with columns containing NaN or inf removed

    Example:
        cleaned = remove_nan_inf(X)
    """
    X_clean = X.copy()
    X_clean = X_clean.replace([np.inf, -np.inf], np.nan)
    X_clean = X_clean.dropna(axis=1, how="any")
    return X_clean


def remove_low_variance(X: pd.DataFrame, threshold: float = 0.0) -> pd.DataFrame:
    """
    Remove columns with variance at or below threshold.

    Args:
        X: Input DataFrame with numeric descriptors
        threshold: Variance threshold (default: 0.0)

    Returns:
        DataFrame with low-variance columns removed

    Example:
        cleaned = remove_low_variance(X, threshold=0.01)
    """
    X_clean = X.copy()
    variances = X_clean.var(ddof=0)
    columns_to_keep = variances[variances > threshold].index
    return X_clean[columns_to_keep]


def remove_correlated(X: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    """
    Remove one column from each pair with absolute correlation above threshold.

    Uses upper triangle strategy to ensure deterministic removal.
    For each correlated pair, removes the second column (higher index).

    Args:
        X: Input DataFrame with numeric descriptors
        threshold: Correlation threshold (default: 0.95)

    Returns:
        DataFrame with highly correlated columns removed

    Example:
        cleaned = remove_correlated(X, threshold=0.9)
    """
    X_clean = X.copy()
    corr_matrix = X_clean.corr().abs()

    upper_triangle = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )

    columns_to_drop = [
        column
        for column in upper_triangle.columns
        if any(upper_triangle[column] > threshold)
    ]

    return X_clean.drop(columns=columns_to_drop)


def clean_vif(X: pd.DataFrame, vif_threshold: float = 10.0) -> pd.DataFrame:
    """
    Remove columns with Variance Inflation Factor (VIF) above threshold.

    Args:
        X: Input DataFrame with numeric descriptors
        vif_threshold: VIF threshold (default: 10.0)

    Returns:
        DataFrame with high-VIF columns removed

    Example:
        cleaned = clean_vif(X, vif_threshold=5.0)
    """
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    X_clean = X.copy()
    while True:
        vif_data = pd.DataFrame()
        vif_data["VIF"] = [
            variance_inflation_factor(X_clean.values, i)
            for i in range(X_clean.shape[1])
        ]
        vif_data["Feature"] = X_clean.columns

        max_vif = vif_data["VIF"].max()
        if max_vif > vif_threshold:
            feature_to_drop = vif_data.loc[
                vif_data["VIF"] == max_vif, "Feature"
            ].values[0]
            X_clean = X_clean.drop(columns=[feature_to_drop])
        else:
            break

    return X_clean


def clean_descriptors(
    X: pd.DataFrame,
    var_threshold: float = 0.0,
    corr_threshold: float = 0.95,
    vif_threshold: float = None,
) -> pd.DataFrame:
    """
    Apply full descriptor cleaning pipeline.

    Steps applied in order:
    1. Remove NaN and inf values
    2. Remove low-variance columns
    3. Remove correlated columns
    4. Remove high-VIF columns (if vif_threshold is not None)

    Args:
        X: Input DataFrame with numeric descriptors
        var_threshold: Variance threshold (default: 0.0)
        corr_threshold: Correlation threshold (default: 0.95)
        vif_threshold: VIF threshold (default: None, if None skip VIF step)

    Returns:
        Cleaned DataFrame

    Example:
        cleaned = clean_descriptors(
            X,
            var_threshold=0.01,
            corr_threshold=0.9,
            vif_threshold=5.0,
        )
    """
    X_clean = remove_nan_inf(X)
    X_clean = remove_low_variance(X_clean, threshold=var_threshold)
    X_clean = remove_correlated(X_clean, threshold=corr_threshold)
    if vif_threshold is not None:
        X_clean = clean_vif(X_clean, vif_threshold=vif_threshold)

    return X_clean


class DataCleaner:
    """
    Simple modular cleaning for QSAR train/test datasets.
    Handles df_features with 'source' column (train/test).
    Each cleaning step is optional. Fully customizable ignore columns.

    Example:
        cleaner = DataCleaner(smiles_col="SMILES", target_col="Activity")
        df_features = cleaner.load_features(train_df, test_df)
        df_clean, results = cleaner.run_pipeline(df_features)
    """

    def __init__(
        self,
        smiles_col: str = "smiles",
        target_col: str = "target",
        ignore_cols: List[str] = None,
    ):
        self.smiles_col = smiles_col
        self.target_col = target_col
        # Flexible ignore columns
        default_ignore = [smiles_col, target_col, "Scaffold", "source"]
        self.ignore_cols = ignore_cols or default_ignore
        if ignore_cols:
            self.ignore_cols = list(set(default_ignore + ignore_cols))  # unique
        self.results = {}

    def load_features(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Load train+test into a single feature DataFrame with a source column.

        Example:
            df_features = cleaner.load_features(train_df, test_df)
        """
        # Only numeric common features
        num_cols_train = train_df.select_dtypes(include=[np.number]).columns
        common_features = [col for col in num_cols_train if col in test_df.columns]
        feature_cols = [col for col in common_features if col not in self.ignore_cols]

        print(
            f"Common numeric features: {len(feature_cols)} (ignored {len(self.ignore_cols)} columns)"
        )

        df_features = pd.concat(
            [
                train_df[feature_cols].assign(source="train"),
                test_df[feature_cols].assign(source="test"),
            ],
            ignore_index=True,
        )

        self.results["feature_cols"] = feature_cols
        self.results["ignore_cols"] = self.ignore_cols
        return df_features

    def impute_median(self, df_features: pd.DataFrame) -> pd.DataFrame:
        """
        Impute with TRAIN median only (no data leakage).

        Example:
            df_features = cleaner.impute_median(df_features)
        """
        train_data = df_features[df_features["source"] == "train"]
        X_cols = train_data.columns.drop("source")

        for col in X_cols:
            median_val = train_data[col].median()
            df_features[col] = df_features[col].fillna(median_val)

        print("Median imputation from train completed")
        return df_features

    def variance_filter(
        self, df_features: pd.DataFrame, threshold: float = 0.01, apply: bool = True
    ) -> pd.DataFrame:
        """
        Remove low variance features (optional).

        Example:
            df_features = cleaner.variance_filter(df_features, threshold=0.02)
        """
        if not apply:
            return df_features
        from sklearn.feature_selection import VarianceThreshold
        X = df_features.drop("source", axis=1)
        selector = VarianceThreshold(threshold=threshold)
        X_filtered = selector.fit_transform(X)

        selected_cols = X.columns[selector.get_support()].tolist()
        df_filtered = pd.DataFrame(X_filtered, columns=selected_cols, index=df_features.index)
        df_filtered["source"] = df_features["source"]

        print(f"Variance filter: {len(selected_cols)} from {len(X.columns)-1}")
        self.results["variance_kept"] = selected_cols
        return df_filtered

    def correlation_filter(
        self,
        df_features: pd.DataFrame,
        threshold: float = 0.95,
        apply: bool = True,
    ) -> pd.DataFrame:
        """
        Remove highly correlated features (optional).

        Example:
            df_features = cleaner.correlation_filter(df_features, threshold=0.9)
        """
        if not apply:
            return df_features

        X = df_features.drop("source", axis=1)
        corr_matrix = X.corr().abs()
        upper_tri = corr_matrix.where(
            np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
        )
        to_drop = [col for col in upper_tri.columns if any(upper_tri[col] > threshold)]

        df_filtered = X.drop(columns=to_drop)
        df_filtered["source"] = df_features["source"]

        print(f"Corr filter: removed {len(to_drop)} correlated features")
        self.results["corr_dropped"] = to_drop
        return df_filtered

    def outlier_removal(
        self,
        df_features: pd.DataFrame,
        contamination: float = 0.05,
        apply: bool = True,
    ) -> pd.DataFrame:
        """
        Remove outliers from TRAIN only (optional, no test contamination).

        Example:
            df_features = cleaner.outlier_removal(df_features, contamination=0.03)
        """
        if not apply:
            return df_features
        from sklearn.ensemble import IsolationForest
        train_data = df_features[df_features["source"] == "train"].drop(
            "source", axis=1
        )
        iso = IsolationForest(contamination=contamination, random_state=42)
        outlier_labels = iso.fit_predict(train_data)
        inlier_mask = outlier_labels == 1

        # Keep test intact, filter only train
        df_clean = df_features[df_features["source"] != "train"].copy()
        train_clean = df_features[df_features["source"] == "train"].iloc[inlier_mask]
        df_clean = pd.concat([df_clean, train_clean], ignore_index=True)

        print(f"Outliers: removed {contamination*100:.0f}% from train only")
        return df_clean

    def run_pipeline(
        self,
        df_features: pd.DataFrame,
        impute: bool = True,
        variance: bool = True,
        correlation: bool = True,
        outliers: bool = True,
        var_thresh: float = 0.01,
        corr_thresh: float = 0.95,
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Complete but modular feature-cleaning pipeline.

        Steps are applied conditionally in a numerically stable order:
            imputation → variance filter → correlation filter → outlier removal

        Returns:
            - full cleaned dataframe (including 'source')
            - dictionary with train/test splits and metadata
        """
        import logging

        logger = logging.getLogger(__name__)

        if "source" not in df_features.columns:
            raise ValueError("Column 'source' is required ('train' / 'test').")

        df = df_features.copy()

        # ------------------
        # Pipeline steps
        # ------------------

        if impute:
            df = self.impute_median(df)

        if variance:
            df = self.variance_filter(df, var_thresh)

        if correlation:
            df = self.correlation_filter(df, corr_thresh)

        if outliers:
            df = self.outlier_removal(df)

        # ------------------
        # Final splits
        # ------------------

        train_clean = df[df["source"] == "train"].drop(columns="source")
        test_clean  = df[df["source"] == "test"].drop(columns="source")

        results = {
            "train_clean": train_clean,
            "test_clean": test_clean,
            "final_features": train_clean.columns.tolist(),
            **dict(self.results),  # copia defensiva
        }

        logger.info("Pipeline completed")
        logger.info(f"Final train shape: {train_clean.shape}")
        logger.info(f"Final test shape: {test_clean.shape}")

        return df, results


# Example usage:

"""
from pharmatoxai.feature_cleaning import DataCleaner

cleaner = QSARDataCleaner(smiles_col='SMILES', target_col='Activity')
df_features = cleaner.load_features(train_df, test_df)
df_clean, results = cleaner.run_pipeline(df_features, impute=True, variance=True, correlation=True, outliers=True)
"""
