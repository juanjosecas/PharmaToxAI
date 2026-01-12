"""
feature_cleaning.py

Descriptor preprocessing utilities for QSAR/QSPR modeling.

Pure numeric cleaning utilities:
- No modeling
- No chemistry decisions
- No feature engineering
- Deterministic behavior
- Train/test-safe imputation (train median only)

Public API (kept stable):
- clean_descriptors(...)
- DataCleaner(...).load_features(...)
- DataCleaner(...).run_pipeline(...)
"""

from __future__ import annotations

from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# Low-level utilities (stateless)
# -----------------------------------------------------------------------------
def remove_columns(X: pd.DataFrame, columns_to_remove: List[str]) -> pd.DataFrame:
    """
    Remove specified columns from the DataFrame.

    Args:
        X: Input DataFrame
        columns_to_remove: List of column names to remove

    Returns:
        DataFrame with specified columns removed
    """
    X_clean = X.copy()
    return X_clean.drop(columns=columns_to_remove, errors="ignore")


def enforce_numeric(X: pd.DataFrame) -> pd.DataFrame:
    """
    Keep numeric columns only and force float64.

    Why:
        - Prevents pandas/numpy weird dtypes (object/structured) that can break
          downstream stats and ML pipelines.
    """
    X_num = X.select_dtypes(include=[np.number]).copy()
    # Force float64 for numerical stability and predictable behavior
    return X_num.astype(np.float64)


def replace_inf_with_nan(X: pd.DataFrame) -> pd.DataFrame:
    """
    Replace +/-inf with NaN.
    """
    Xc = X.copy()
    return Xc.replace([np.inf, -np.inf], np.nan)


def drop_cols_by_nan_frac(X: pd.DataFrame, max_nan_frac: float) -> pd.DataFrame:
    """
    Drop columns whose NaN fraction is strictly greater than max_nan_frac.

    Args:
        max_nan_frac: fraction in [0,1]. Example: 0.2 means allow up to 20% NaN.
    """
    if not (0.0 <= max_nan_frac <= 1.0):
        raise ValueError("max_nan_frac must be in [0, 1]")

    nan_frac = X.isna().mean(axis=0)
    cols_keep = nan_frac[nan_frac <= max_nan_frac].index
    return X.loc[:, cols_keep]


def remove_nan_inf(
    X: pd.DataFrame,
    max_nan_frac: float = 0.2,
) -> pd.DataFrame:
    """
    Replace infinities with NaN and drop columns exceeding max_nan_frac NaNs.

    Note:
        - This function does NOT impute; it only removes columns.
        - Row filtering is not done here (you can decide that elsewhere).

    Args:
        X: Input DataFrame
        max_nan_frac: max allowed NaN fraction per column

    Returns:
        DataFrame with bad columns removed
    """
    Xc = replace_inf_with_nan(X)
    Xc = drop_cols_by_nan_frac(Xc, max_nan_frac=max_nan_frac)
    return Xc


def impute_median_train(
    X_train: pd.DataFrame,
    X_other: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame]]:
    """
    Median imputation using TRAIN only (no leakage).

    Args:
        X_train: train matrix
        X_other: optional other matrix (e.g., test) aligned to train columns

    Returns:
        (X_train_imputed, X_other_imputed or None)
    """
    medians = X_train.median(axis=0)
    X_train_imp = X_train.fillna(medians)

    if X_other is not None:
        X_other_imp = X_other.fillna(medians)
        return X_train_imp, X_other_imp

    return X_train_imp, None


def remove_low_variance(X: pd.DataFrame, threshold: float = 0.0) -> pd.DataFrame:
    """
    Remove columns with variance at or below threshold.

    Args:
        threshold: variance threshold (ddof=0)
    """
    variances = X.var(axis=0, ddof=0)
    cols_keep = variances[variances > threshold].index
    return X.loc[:, cols_keep]


def remove_correlated(X: pd.DataFrame, threshold: float = 0.95) -> pd.DataFrame:
    """
    Remove one column from each pair with abs(corr) > threshold.

    Strategy:
        - Compute abs correlation
        - Use upper triangle
        - Drop columns that correlate above threshold with any earlier column
    """
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if (upper[c] > threshold).any()]
    return X.drop(columns=to_drop)


def clean_vif(X: pd.DataFrame, vif_threshold: float = 10.0) -> pd.DataFrame:
    """
    Remove columns with VIF above threshold (iterative).

    Notes:
        - VIF is expensive O(p^3)-ish depending on solver.
        - Prefer using this only after variance+correlation filtering.

    Args:
        vif_threshold: drop the feature with max VIF until all <= threshold
    """
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    Xc = X.copy()

    # If only 1 feature, VIF isn't meaningful; just return it
    if Xc.shape[1] <= 1:
        return Xc

    while True:
        vifs = pd.Series(
            [variance_inflation_factor(Xc.values, i) for i in range(Xc.shape[1])],
            index=Xc.columns,
        )

        max_vif = float(vifs.max())
        if max_vif <= vif_threshold:
            break

        # Drop the worst offender (deterministic: first idxmax)
        worst = str(vifs.idxmax())
        Xc = Xc.drop(columns=[worst])

        if Xc.shape[1] <= 1:
            break

    return Xc


def remove_low_cardinality(
    train: pd.DataFrame,
    test: pd.DataFrame,
    min_unique: int = 5,
    min_frac: float = 0.01,
):
    """
    Remove features with low effective cardinality.

    Criteria (OR):
    - n_unique < min_unique
    - n_unique / n_train < min_frac
    """

    n_train = len(train)

    nunique = train.nunique(dropna=False)
    frac = nunique / n_train

    keep_cols = nunique[(nunique >= min_unique) & (frac >= min_frac)].index.tolist()

    return (
        train[keep_cols],
        test[keep_cols],
        {
            "removed_low_cardinality": int(len(train.columns) - len(keep_cols)),
            "kept": keep_cols,
            "min_unique": min_unique,
            "min_frac": min_frac,
        },
    )



def remove_distribution_shift(
    train: pd.DataFrame,
    test: pd.DataFrame,
    ks_threshold: float = 0.3,
    min_samples: int = 20,
):
    """
    Remove features with strong train/test distribution shift
    measured by Kolmogorov–Smirnov statistic.
    """
    from scipy.stats import ks_2samp

    keep_cols = []
    ks_scores = {}

    for col in train.columns:
        x = train[col].dropna()
        y = test[col].dropna()

        if len(x) < min_samples or len(y) < min_samples:
            # no evidencia suficiente → conservar
            keep_cols.append(col)
            continue

        ks = ks_2samp(x, y).statistic
        ks_scores[col] = ks

        if ks <= ks_threshold:
            keep_cols.append(col)

    return (
        train[keep_cols],
        test[keep_cols],
        {
            "removed_shifted": int(len(train.columns) - len(keep_cols)),
            "ks_threshold": ks_threshold,
            "ks_scores": ks_scores,
        },
    )





def remove_low_signal_regression(
    train: pd.DataFrame,
    test: pd.DataFrame,
    y_train: pd.Series,
    min_abs_spearman: float = 0.05,
):
    """
    Remove features with negligible univariate monotonic signal
    (Spearman correlation).
    """
    from scipy.stats import spearmanr

    keep_cols = []
    scores = {}

    for col in train.columns:
        x = train[col]

        if x.nunique() <= 1:
            continue

        r, _ = spearmanr(x, y_train)
        scores[col] = r

        if abs(r) >= min_abs_spearman:
            keep_cols.append(col)

    return (
        train[keep_cols],
        test[keep_cols],
        {
            "removed_low_signal": int(len(train.columns) - len(keep_cols)),
            "min_abs_spearman": min_abs_spearman,
            "spearman_scores": scores,
        },
    )





def remove_low_signal_classification(
    train: pd.DataFrame,
    test: pd.DataFrame,
    y_train: pd.Series,
    min_auc_delta: float = 0.02,
):
    """
    Remove features with univariate AUC close to random (0.5).
    """
    from sklearn.metrics import roc_auc_score

    keep_cols = []
    scores = {}

    for col in train.columns:
        x = train[col]

        if x.nunique() <= 1:
            continue

        try:
            auc = roc_auc_score(y_train, x)
        except ValueError:
            continue

        scores[col] = auc

        if abs(auc - 0.5) >= min_auc_delta:
            keep_cols.append(col)

    return (
        train[keep_cols],
        test[keep_cols],
        {
            "removed_low_signal": int(len(train.columns) - len(keep_cols)),
            "min_auc_delta": min_auc_delta,
            "auc_scores": scores,
        },
    )


def collapse_descriptor_families(
    train: pd.DataFrame,
    test: pd.DataFrame,
    y_train: pd.Series | None = None,
    prefix_sep: str = "_",
    strategy: str = "variance",  # "variance" | "signal"
):
    """
    Collapse descriptor families keeping one representative per prefix.

    strategy:
    - "variance": keep highest-variance feature
    - "signal": keep highest |Spearman| (requires y_train)
    """

    from collections import defaultdict
    import numpy as np
    from scipy.stats import spearmanr

    groups = defaultdict(list)
    for col in train.columns:
        prefix = col.split(prefix_sep)[0]
        groups[prefix].append(col)

    keep_cols = []

    for prefix, cols in groups.items():
        if len(cols) == 1:
            keep_cols.append(cols[0])
            continue

        if strategy == "variance":
            var = train[cols].var()
            keep_cols.append(var.idxmax())

        elif strategy == "signal":
            if y_train is None:
                raise ValueError("y_train required for strategy='signal'")
            scores = {c: abs(spearmanr(train[c], y_train)[0]) for c in cols}
            keep_cols.append(max(scores, key=scores.get))

        else:
            raise ValueError("strategy must be 'variance' or 'signal'")

    return (
        train[keep_cols],
        test[keep_cols],
        {
            "collapsed_families": len(train.columns) - len(keep_cols),
            "strategy": strategy,
        },
    )

def feature_to_sample_ratio(n_features: int, n_samples: int) -> float:
    return n_features / n_samples


def clean_descriptors(
    X: pd.DataFrame,
    max_nan_frac: float = 0.2,
    var_threshold: float = 0.0,
    corr_threshold: float = 0.95,
    vif_threshold: Optional[float] = None,
) -> pd.DataFrame:
    """
    Stateless descriptor cleaning for a single matrix (no train/test split).

    Order:
        numeric -> NaN/inf column drop -> low variance -> correlation -> VIF

    Args:
        X: input descriptor matrix
        max_nan_frac: drop columns with NaN fraction > this
        var_threshold: variance filter threshold
        corr_threshold: correlation filter threshold
        vif_threshold: if not None, apply VIF pruning

    Returns:
        Cleaned numeric DataFrame
    """
    Xc = enforce_numeric(X)
    Xc = remove_nan_inf(Xc, max_nan_frac=max_nan_frac)
    Xc = remove_low_variance(Xc, threshold=var_threshold)
    Xc = remove_correlated(Xc, threshold=corr_threshold)
    if vif_threshold is not None:
        Xc = clean_vif(Xc, vif_threshold=vif_threshold)
    return Xc


# -----------------------------------------------------------------------------
# Train/Test-safe cleaner (stateful wrapper)
# -----------------------------------------------------------------------------
class DataCleaner:
    """
    Modular cleaning for QSAR train/test datasets.
    Handles a combined df_features with 'source' column (train/test).

    Key properties:
        - Numeric-only
        - Drops high-NaN columns BEFORE imputation
        - Median imputation uses TRAIN only
        - Feature selection steps (variance/correlation) fit on TRAIN only
        - Test is always aligned to final TRAIN feature set

    Example:
        cleaner = DataCleaner(smiles_col="SMILES", target_col="Activity")
        df_features = cleaner.load_features(train_df, test_df)
        df_clean, results = cleaner.run_pipeline(
            df_features,
            max_nan_frac=0.2,
            impute=True,
            variance=True,
            correlation=True,
            outliers=False,
        )
    """

    def __init__(
        self,
        smiles_col: str = "smiles",
        target_col: str = "target",
        ignore_cols: Optional[List[str]] = None,
    ):
        self.smiles_col = smiles_col
        self.target_col = target_col

        # Always ignore these if present
        default_ignore = [smiles_col, target_col, "Scaffold", "source"]

        # Merge + unique
        self.ignore_cols = list(set(default_ignore + (ignore_cols or [])))

        # Stores metadata about what happened
        self.results: Dict = {}

    def load_features(self, train_df: pd.DataFrame, test_df: pd.DataFrame) -> pd.DataFrame:
        """
        Load train+test into a single numeric feature DataFrame with a 'source' column.

        Policy:
            - Use numeric columns from TRAIN
            - Keep only features present in TEST
            - Drop ignore_cols
        """
        # Numeric columns in train
        num_cols_train = train_df.select_dtypes(include=[np.number]).columns.tolist()

        # Common columns with test
        common = [c for c in num_cols_train if c in test_df.columns]

        # Exclude ignore
        feature_cols = [c for c in common if c not in self.ignore_cols]

        self.results["feature_cols_initial"] = feature_cols
        self.results["ignore_cols"] = self.ignore_cols

        df_features = pd.concat(
            [
                train_df[feature_cols].assign(source="train"),
                test_df[feature_cols].assign(source="test"),
            ],
            ignore_index=True,
        )

        return df_features

    def run_pipeline(
        self,
        df_features: pd.DataFrame,
        # NEW: max NaN tolerated before imputation
        max_nan_frac: float = 0.2,
        # steps
        impute: bool = True,
        variance: bool = True,
        correlation: bool = True,
        outliers: bool = False,
        # thresholds
        var_thresh: float = 0.01,
        corr_thresh: float = 0.95,
        # outliers config (kept simple)
        outlier_contamination: float = 0.05,
        outlier_random_state: int = 42,
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Complete but modular feature-cleaning pipeline.

        Applied in a stable order:
            numeric → drop high-NaN cols → impute (train median) → variance → correlation → optional outliers

        Args:
            df_features: combined dataframe with 'source' column
            max_nan_frac: if a column has NaN fraction > this, drop it (before imputation)
            impute: median imputation (train-only)
            variance: variance filtering (fit on train)
            correlation: correlation filtering (fit on train)
            outliers: remove outliers from train only (IsolationForest)
            var_thresh: variance threshold
            corr_thresh: correlation threshold
            outlier_contamination: IsolationForest contamination
            outlier_random_state: seed

        Returns:
            (df_clean_with_source, results_dict)
        """
        if "source" not in df_features.columns:
            raise ValueError("Column 'source' is required ('train' / 'test').")

        df = df_features.copy()

        # ------------------
        # Split
        # ------------------
        train = df[df["source"] == "train"].drop(columns="source")
        test = df[df["source"] == "test"].drop(columns="source")

        # ------------------
        # Numeric enforcement + inf handling + NaN column drop
        # ------------------
        train = enforce_numeric(train)
        test = enforce_numeric(test)

        train = remove_nan_inf(train, max_nan_frac=max_nan_frac)

        # Align test strictly to remaining train columns (and same order)
        test = test.reindex(columns=train.columns)

        self.results["after_naninf_features"] = train.columns.tolist()
        self.results["max_nan_frac"] = max_nan_frac

        # ------------------
        # Impute (train median only)
        # ------------------
        if impute:
            train, test = impute_median_train(train, test)
            self.results["imputation"] = "median_train"
        else:
            self.results["imputation"] = "none"

        # ------------------
        # Variance filter (fit on train)
        # ------------------
        if variance:
            cols_keep = remove_low_variance(train, threshold=var_thresh).columns.tolist()
            train = train[cols_keep]
            test = test[cols_keep]
            self.results["variance_kept"] = cols_keep
            self.results["var_thresh"] = var_thresh

        # ------------------
        # Correlation filter (fit on train)
        # ------------------
        if correlation:
            cols_keep = remove_correlated(train, threshold=corr_thresh).columns.tolist()
            train = train[cols_keep]
            test = test[cols_keep]
            self.results["corr_kept"] = cols_keep
            self.results["corr_thresh"] = corr_thresh

        # ------------------
        # Optional outlier removal (train only)
        # ------------------
        if outliers:
            from sklearn.ensemble import IsolationForest

            iso = IsolationForest(
                contamination=outlier_contamination,
                random_state=outlier_random_state,
                n_jobs=-1,
            )
            mask = iso.fit_predict(train) == 1  # 1=inlier, -1=outlier
            train = train.loc[mask].copy()

            self.results["outliers"] = {
                "enabled": True,
                "contamination": outlier_contamination,
                "random_state": outlier_random_state,
                "n_removed_train": int((~mask).sum()),
            }
        else:
            self.results["outliers"] = {"enabled": False}

        # ------------------
        # Rebuild combined df
        # ------------------
        df_clean = pd.concat(
            [
                train.assign(source="train"),
                test.assign(source="test"),
            ],
            ignore_index=True,
        )

        results = {
            "train_clean": train,
            "test_clean": test,
            "final_features": train.columns.tolist(),
            **dict(self.results),
        }

        return df_clean, results


# -----------------------------------------------------------------------------
# Example usage (kept as a comment)
# -----------------------------------------------------------------------------
"""
from pharmatoxai.feature_cleaning import DataCleaner, clean_descriptors

# Stateless single-matrix cleaning
X_clean = clean_descriptors(
    X,
    max_nan_frac=0.2,
    var_threshold=0.01,
    corr_threshold=0.95,
    vif_threshold=None,
)

# Train/test safe cleaning
cleaner = DataCleaner(smiles_col="SMILES", target_col="Activity")
df_features = cleaner.load_features(train_df, test_df)
df_clean, results = cleaner.run_pipeline(
    df_features,
    max_nan_frac=0.2,   # NEW: drop cols with >20% NaN BEFORE impute
    impute=True,
    variance=True,
    correlation=True,
    outliers=False,
    var_thresh=0.01,
    corr_thresh=0.95,
)
X_train_clean = results["train_clean"]
X_test_clean  = results["test_clean"]
"""
