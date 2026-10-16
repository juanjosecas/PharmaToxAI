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
    Remove features with low effective cardinality. Cardinality is defined 
    as the number of unique values (including NaN) in the training set.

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

    import numpy as np
    from scipy.stats import spearmanr
    from collections import defaultdict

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

def remove_multicollinearity_pca(
    X: pd.DataFrame, var_retained: float = 0.95
) -> pd.DataFrame:
    """
    Reduce redundancy via PCA retaining a defined variance fraction.

    Args:
        X: input descriptor matrix
        var_retained: fraction of total variance to preserve (0–1)

    Returns:
        Transformed DataFrame with reduced dimensions.
    """
    from sklearn.decomposition import PCA

    Xc = enforce_numeric(X)
    Xc = replace_inf_with_nan(Xc).fillna(Xc.median())

    pca = PCA(n_components=var_retained, svd_solver="full")
    X_reduced = pca.fit_transform(Xc)

    cols = [f"PC{i + 1}" for i in range(X_reduced.shape[1])]
    return pd.DataFrame(X_reduced, index=X.index, columns=cols)

def remove_constant_ratio_features(
    X: pd.DataFrame, max_ratio: float = 0.95
) -> pd.DataFrame:
    """
    Drop features dominated by a single constant value.

    Args:
        X: input DataFrame
        max_ratio: maximum allowed ratio for most frequent value

    Returns:
        Cleaned DataFrame
    """
    cols_keep = []
    for c in X.columns:
        top_ratio = X[c].value_counts(normalize=True, dropna=False).iloc[0]
        if top_ratio <= max_ratio:
            cols_keep.append(c)
    return X[cols_keep]


def remove_high_leverage_outliers(
    X: pd.DataFrame, leverage_thresh: float = 3.0
) -> pd.DataFrame:
    """
    Remove high-leverage points based on the Hat matrix (influence measure).

    Args:
        X: numeric descriptor DataFrame
        leverage_thresh: cutoff for influence (typical 3*(p+1)/n)

    Returns:
        DataFrame with outlier rows removed
    """
    import numpy as np

    Xc = enforce_numeric(X).fillna(X.median())
    X_design = np.column_stack([np.ones(Xc.shape[0]), Xc.values])
    H = X_design @ np.linalg.pinv(X_design.T @ X_design) @ X_design.T
    leverage = np.diag(H)

    mask = leverage < leverage_thresh * np.mean(leverage)
    return Xc.loc[mask]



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
    Extended with PCA, constant-ratio filtering and high-leverage removal.
    """

    def __init__(
        self,
        smiles_col: str = "smiles",
        target_col: str = "target",
        ignore_cols: Optional[List[str]] = None,
    ):
        self.smiles_col = smiles_col
        self.target_col = target_col
        default_ignore = [smiles_col, target_col, "Scaffold", "source"]
        self.ignore_cols = list(set(default_ignore + (ignore_cols or [])))
        self.results: Dict = {}

    def load_features(
        self, train_df: pd.DataFrame, test_df: pd.DataFrame
    ) -> pd.DataFrame:
        num_cols_train = train_df.select_dtypes(include=[np.number]).columns.tolist()
        common = [c for c in num_cols_train if c in test_df.columns]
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
        max_nan_frac: float = 0.2,
        impute: bool = True,
        variance: bool = True,
        correlation: bool = True,
        outliers: bool = False,
        var_thresh: float = 0.01,
        corr_thresh: float = 0.95,
        outlier_contamination: float = 0.05,
        outlier_random_state: int = 42,
        # --- New flags ---
        pca_reduce: bool = False,
        remove_constant: bool = True,
        remove_leverage: bool = True,
        pca_var_retained: float = 0.95,
        const_ratio_thresh: float = 0.95,
        leverage_thresh: float = 3.0,
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Extended feature-cleaning pipeline:
        numeric → NaN/inf → impute → low variance → correlation → constant ratio → high leverage → PCA(optional)
        """

        if "source" not in df_features.columns:
            raise ValueError("Column 'source' is required ('train' / 'test').")

        df = df_features.copy()
        train = df[df["source"] == "train"].drop(columns="source")
        test = df[df["source"] == "test"].drop(columns="source")

        # --- Numeric enforcement + inf/NaN handling ---
        train = enforce_numeric(train)
        test = enforce_numeric(test)
        train = remove_nan_inf(train, max_nan_frac=max_nan_frac)
        test = test.reindex(columns=train.columns)

        self.results["after_naninf_features"] = train.columns.tolist()
        self.results["max_nan_frac"] = max_nan_frac

        # --- Median imputation ---
        if impute:
            train, test = impute_median_train(train, test)
            self.results["imputation"] = "median_train"
        else:
            self.results["imputation"] = "none"

        # --- Variance filtering ---
        if variance:
            cols_keep = remove_low_variance(
                train, threshold=var_thresh
            ).columns.tolist()
            train, test = train[cols_keep], test[cols_keep]
            self.results["variance_kept"] = cols_keep
            self.results["var_thresh"] = var_thresh

        # --- Correlation filtering ---
        if correlation:
            cols_keep = remove_correlated(train, threshold=corr_thresh).columns.tolist()
            train, test = train[cols_keep], test[cols_keep]
            self.results["corr_kept"] = cols_keep
            self.results["corr_thresh"] = corr_thresh

        # --- Constant-ratio features ---
        if remove_constant:
            before = train.shape[1]
            train = remove_constant_ratio_features(train, max_ratio=const_ratio_thresh)
            test = test.reindex(columns=train.columns)
            removed = before - train.shape[1]
            self.results["constant_ratio_removed"] = removed
            self.results["constant_ratio_thresh"] = const_ratio_thresh

        # --- High-leverage outlier removal ---
        if remove_leverage:
            before_n = train.shape[0]
            train = remove_high_leverage_outliers(
                train, leverage_thresh=leverage_thresh
            )
            removed_n = before_n - train.shape[0]
            self.results["leverage_removed"] = removed_n
            self.results["leverage_thresh"] = leverage_thresh

        # --- Optional PCA compression ---
        if pca_reduce:
            # Fit PCA and its prerequisite imputation on TRAIN only.
            # Fitting a separate PCA on TEST changes the feature basis and leaks
            # information from the held-out set into its representation.
            from sklearn.decomposition import PCA

            train_medians = train.median(axis=0)
            train_input = train.fillna(train_medians)
            test_input = test.fillna(train_medians)
            if train_input.isna().any().any() or test_input.isna().any().any():
                raise ValueError("PCA requires non-empty, imputable training features")
            pca = PCA(n_components=pca_var_retained, svd_solver="full")
            train_values = pca.fit_transform(train_input)
            test_values = pca.transform(test_input)
            pc_cols = [f"PC{i + 1}" for i in range(train_values.shape[1])]
            train = pd.DataFrame(train_values, index=train.index, columns=pc_cols)
            test = pd.DataFrame(test_values, index=test.index, columns=pc_cols)
            self.results["pca_enabled"] = True
            self.results["pca_var_retained"] = pca_var_retained
            self.results["pca_explained_variance_ratio"] = pca.explained_variance_ratio_.tolist()
            self.results["pca_model"] = pca
        else:
            self.results["pca_enabled"] = False

        # --- Optional outlier removal ---
        if outliers:
            from sklearn.ensemble import IsolationForest

            iso = IsolationForest(
                contamination=outlier_contamination,
                random_state=outlier_random_state,
                n_jobs=-1,
            )
            mask = iso.fit_predict(train) == 1
            train = train.loc[mask].copy()
            self.results["outliers"] = {
                "enabled": True,
                "contamination": outlier_contamination,
                "random_state": outlier_random_state,
                "n_removed_train": int((~mask).sum()),
            }
        else:
            self.results["outliers"] = {"enabled": False}

        # --- Recombine and return ---
        df_clean = pd.concat(
            [train.assign(source="train"), test.assign(source="test")],
            ignore_index=True,
        )

        results = {
            "train_clean": train,
            "test_clean": test,
            "final_features": train.columns.tolist(),
            **dict(self.results),
        }

        return df_clean, results


# =============================================================================
# Feature selection and ranking
# =============================================================================


def select_features_by_importance(
    X: pd.DataFrame,
    y: pd.Series,
    method: str = "rf",
    n_features: Optional[int] = None,
    percentile: Optional[float] = None,
    random_state: int = 42,
    n_jobs: int = -1,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Select features based on importance scores from Random Forest or permutation.

    Uses machine learning to rank features by their predictive importance,
    then filters the feature matrix to keep only the top-ranked features.

    Args:
        X: Feature matrix (DataFrame or array)
        y: Target vector (regression or classification)
        method: Importance method - "rf" (Random Forest) or "permutation"
        n_features: Keep exactly this many top features. If None, uses percentile.
        percentile: Keep top percentile of features (0-100). Ignored if n_features is set.
        random_state: Random seed for reproducibility
        n_jobs: Number of parallel jobs (-1 uses all cores)

    Returns:
        Tuple of (X_selected, info_dict) where:
        - X_selected: DataFrame with selected features only
        - info_dict: Contains feature_names, importances, ranking, n_removed

    Raises:
        ValueError: If method is invalid or all features would be removed

    Example:
        >>> from pharmatoxai.feature_cleaning import select_features_by_importance
        >>> X_selected, info = select_features_by_importance(
        ...     X, y, method='rf', n_features=20
        ... )
        >>> print(f"Selected {len(info['selected_features'])} features")
        >>> print(info['importances'][:5])
    """
    from sklearn.inspection import permutation_importance
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

    X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    original_features = list(X_df.columns)

    if X_df.empty or len(y) == 0:
        raise ValueError("X and y cannot be empty")

    if len(X_df) != len(y):
        raise ValueError(f"X and y length mismatch: {len(X_df)} vs {len(y)}")

    # Determine task type
    if pd.api.types.is_numeric_dtype(y):
        is_regression = y.nunique() > 20
    else:
        is_regression = False

    # Train model for importance
    if method == "rf":
        if is_regression:
            model = RandomForestRegressor(
                n_estimators=100,
                random_state=random_state,
                n_jobs=n_jobs,
                max_depth=10,
            )
        else:
            model = RandomForestClassifier(
                n_estimators=100,
                random_state=random_state,
                n_jobs=n_jobs,
                max_depth=10,
            )
        model.fit(X_df, y)
        importances = model.feature_importances_

    elif method == "permutation":
        if is_regression:
            model = RandomForestRegressor(
                n_estimators=50,
                random_state=random_state,
                n_jobs=n_jobs,
                max_depth=8,
            )
        else:
            model = RandomForestClassifier(
                n_estimators=50,
                random_state=random_state,
                n_jobs=n_jobs,
                max_depth=8,
            )
        model.fit(X_df, y)
        perm = permutation_importance(
            model, X_df, y, n_repeats=10, random_state=random_state, n_jobs=n_jobs
        )
        importances = perm.importances_mean

    else:
        raise ValueError(f"Unknown method: {method}. Use 'rf' or 'permutation'")

    # Rank features
    ranking = np.argsort(-importances)
    ranked_features = [original_features[i] for i in ranking]
    ranked_importances = importances[ranking]

    # Determine number of features to keep
    if n_features is not None:
        if n_features < 1 or n_features > len(original_features):
            raise ValueError(
                f"n_features must be in [1, {len(original_features)}], got {n_features}"
            )
        n_keep = n_features
    elif percentile is not None:
        if not (0 < percentile <= 100):
            raise ValueError("percentile must be in (0, 100]")
        n_keep = max(1, int(len(original_features) * percentile / 100))
    else:
        # Default: keep features with cumulative importance >= 90%
        cumsum = np.cumsum(ranked_importances)
        cumsum_normalized = cumsum / cumsum[-1]
        n_keep = np.argmax(cumsum_normalized >= 0.90) + 1
        n_keep = max(1, n_keep)

    selected_features = ranked_features[:n_keep]
    X_selected = X_df[selected_features].copy()

    info = {
        "method": method,
        "selected_features": selected_features,
        "feature_importances": dict(zip(ranked_features, ranked_importances)),
        "n_removed": len(original_features) - len(selected_features),
        "n_selected": len(selected_features),
        "importances": ranked_importances,
        "ranking": ranking,
    }

    return X_selected, info


def robust_scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    method: str = "robust",
) -> Tuple[pd.DataFrame, pd.DataFrame, Any]:
    """
    Scale features using train statistics, safe for regression with outliers.

    Fits scaler on training data only, then applies to test data to prevent
    information leakage. Supports multiple scaling methods.

    Args:
        X_train: Training feature matrix
        X_test: Test feature matrix (must have same columns as X_train)
        method: Scaling method - "robust", "standard", "minmax", "yeo-johnson", "quantile"
                - robust: RobustScaler (resists outliers)
                - standard: StandardScaler (zero mean, unit variance)
                - minmax: MinMaxScaler (scales to [0,1])
                - yeo-johnson: PowerTransformer (variance stabilization)
                - quantile: QuantileTransformer (maps to uniform/normal)

    Returns:
        Tuple of (X_train_scaled, X_test_scaled, scaler) where:
        - X_train_scaled: Scaled training features
        - X_test_scaled: Scaled test features
        - scaler: Fitted scaler object for future use

    Raises:
        ValueError: If X_train and X_test have different columns or method is invalid

    Example:
        >>> from pharmatoxai.feature_cleaning import robust_scale_features
        >>> X_tr_scaled, X_te_scaled, scaler = robust_scale_features(
        ...     X_train, X_test, method='robust'
        ... )
    """
    from sklearn.preprocessing import (
        RobustScaler,
        MinMaxScaler,
        StandardScaler,
        PowerTransformer,
        QuantileTransformer,
    )

    if not isinstance(X_train, pd.DataFrame):
        X_train = pd.DataFrame(X_train)
    if not isinstance(X_test, pd.DataFrame):
        X_test = pd.DataFrame(X_test)

    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("X_train and X_test must have the same columns")

    if X_train.empty or X_test.empty:
        raise ValueError("X_train and X_test cannot be empty")

    # Select scaler
    if method == "robust":
        scaler = RobustScaler()
    elif method == "standard":
        scaler = StandardScaler()
    elif method == "minmax":
        scaler = MinMaxScaler()
    elif method == "yeo-johnson":
        scaler = PowerTransformer(method="yeo-johnson")
    elif method == "quantile":
        scaler = QuantileTransformer(output_distribution="normal")
    else:
        raise ValueError(
            f"Unknown method: {method}. "
            "Use 'robust', 'standard', 'minmax', 'yeo-johnson', or 'quantile'"
        )

    # Fit on training data only
    scaler.fit(X_train)

    # Transform both
    X_train_scaled = pd.DataFrame(
        scaler.transform(X_train), columns=X_train.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X_test.columns, index=X_test.index
    )

    return X_train_scaled, X_test_scaled, scaler


# =============================================================================
# Example usage (kept as a comment)
# =============================================================================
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


# =============================================================================
# Feature selection with budget constraints and descriptor analysis
# =============================================================================


def select_features_fixed_budget(
    X: pd.DataFrame,
    y: pd.Series,
    n_features: int,
    method: str = "rf",
    random_state: int = 42,
    n_jobs: int = -1,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Select exactly N features based on importance, enforcing a strict budget.

    Useful for deployment scenarios where the number of features is constrained
    by computational, regulatory, or cost limits. Ranks features by importance
    and selects the top N, ensuring reproducibility.

    Args:
        X: Feature matrix (DataFrame or array)
        y: Target vector (regression or classification)
        n_features: Exact number of features to select (must be > 0 and <= n_total_features)
        method: Importance method - "rf" (Random Forest) or "permutation"
        random_state: Random seed for reproducibility
        n_jobs: Number of parallel jobs (-1 uses all cores)

    Returns:
        Tuple of (X_selected, info_dict) where:
        - X_selected: DataFrame with exactly n_features selected features
        - info_dict: Contains selected_features, importances, dropped_features, method

    Raises:
        ValueError: If n_features is invalid or all features would be removed

    Example:
        >>> from pharmatoxai.feature_cleaning import select_features_fixed_budget
        >>> X_final, info = select_features_fixed_budget(
        ...     X, y, n_features=15, method='rf'
        ... )
        >>> print(f"Selected exactly {len(info['selected_features'])} features")
        >>> print(f"Dropped features: {info['dropped_features']}")
    """
    from sklearn.inspection import permutation_importance
    from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

    X_df = X.copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
    total_features = len(X_df.columns)
    original_features = list(X_df.columns)

    if n_features < 1 or n_features > total_features:
        raise ValueError(
            f"n_features must be in [1, {total_features}], got {n_features}"
        )

    if len(X_df) != len(y):
        raise ValueError(f"X and y length mismatch: {len(X_df)} vs {len(y)}")

    # Determine task type
    is_regression = y.nunique() > 20 if pd.api.types.is_numeric_dtype(y) else False

    # Train model for importance
    if method == "rf":
        n_est = 100 if n_features >= 20 else 50
        if is_regression:
            model = RandomForestRegressor(
                n_estimators=n_est,
                random_state=random_state,
                n_jobs=n_jobs,
                max_depth=10,
            )
        else:
            model = RandomForestClassifier(
                n_estimators=n_est,
                random_state=random_state,
                n_jobs=n_jobs,
                max_depth=10,
            )
        model.fit(X_df, y)
        importances = model.feature_importances_

    elif method == "permutation":
        if is_regression:
            model = RandomForestRegressor(
                n_estimators=50,
                random_state=random_state,
                n_jobs=n_jobs,
                max_depth=8,
            )
        else:
            model = RandomForestClassifier(
                n_estimators=50,
                random_state=random_state,
                n_jobs=n_jobs,
                max_depth=8,
            )
        model.fit(X_df, y)
        perm = permutation_importance(
            model, X_df, y, n_repeats=10, random_state=random_state, n_jobs=n_jobs
        )
        importances = perm.importances_mean

    else:
        raise ValueError(f"Unknown method: {method}. Use 'rf' or 'permutation'")

    # Rank and select top N
    ranking = np.argsort(-importances)
    ranked_features = [original_features[i] for i in ranking]
    ranked_importances = importances[ranking]

    selected_features = ranked_features[:n_features]
    dropped_features = ranked_features[n_features:]
    X_selected = X_df[selected_features].copy()

    info = {
        "selected_features": selected_features,
        "dropped_features": dropped_features,
        "feature_importances": dict(zip(ranked_features, ranked_importances)),
        "method": method,
        "n_features_requested": n_features,
        "n_features_selected": len(selected_features),
        "importances": ranked_importances[:n_features],
    }

    return X_selected, info


def analyze_descriptor_distribution(
    X: pd.DataFrame,
    y: Optional[pd.Series] = None,
    percentile_threshold: float = 0.95,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Analyze statistical distribution of descriptors for quality assessment.

    Provides comprehensive statistics on descriptor ranges, skewness, kurtosis,
    and variance to identify potential outliers or distributions issues that
    may impact model performance.

    Args:
        X: Feature matrix (descriptors)
        y: Optional target vector for correlation analysis
        percentile_threshold: Percentile for outlier detection (0-1). Default 0.95 = top 5%
        verbose: If True, print summary statistics

    Returns:
        Dictionary with keys:
        - descriptors: Descriptor-level statistics (mean, std, min, max, skewness, kurtosis)
        - outlier_features: Features with outliers beyond percentile threshold
        - high_variance_features: Features with variance > mean
        - skewed_features: Features with |skewness| > 1.0 (moderately skewed)
        - feature_ranges: (min, max, 5th percentile, 95th percentile) for each feature

    Example:
        >>> from pharmatoxai.feature_cleaning import analyze_descriptor_distribution
        >>> stats = analyze_descriptor_distribution(X_descriptors, verbose=True)
        >>> print(f"Skewed features: {stats['skewed_features']}")
        >>> print(f"Outlier count by feature: {stats['outlier_features']}")
    """
    from scipy.stats import skew, kurtosis

    X_array = np.asarray(X)
    feature_names = list(X.columns) if isinstance(X, pd.DataFrame) else [f"feat_{i}" for i in range(X_array.shape[1])]

    n_samples, n_features = X_array.shape
    descriptors = {}
    outlier_features = {}
    high_variance_features = []
    skewed_features = []
    feature_ranges = {}

    lower_percentile = (1 - percentile_threshold) * 100
    upper_percentile = percentile_threshold * 100

    for i, fname in enumerate(feature_names):
        col = X_array[:, i]
        col_clean = col[~np.isnan(col) & ~np.isinf(col)]

        if len(col_clean) == 0:
            continue

        mean_val = np.mean(col_clean)
        std_val = np.std(col_clean)
        min_val = np.min(col_clean)
        max_val = np.max(col_clean)
        skew_val = skew(col_clean)
        kurt_val = kurtosis(col_clean)
        p5 = np.percentile(col_clean, lower_percentile)
        p95 = np.percentile(col_clean, upper_percentile)

        descriptors[fname] = {
            "mean": float(mean_val),
            "std": float(std_val),
            "min": float(min_val),
            "max": float(max_val),
            "skewness": float(skew_val),
            "kurtosis": float(kurt_val),
            "cv": float(std_val / abs(mean_val)) if mean_val != 0 else np.inf,
        }

        feature_ranges[fname] = (float(min_val), float(max_val), float(p5), float(p95))

        # Identify outliers beyond percentile range
        n_below = np.sum(col_clean < p5)
        n_above = np.sum(col_clean > p95)
        if n_below > 0 or n_above > 0:
            outlier_features[fname] = {"below": int(n_below), "above": int(n_above)}

        # Identify high variance features
        if std_val > abs(mean_val):
            high_variance_features.append(fname)

        # Identify skewed features
        if abs(skew_val) > 1.0:
            skewed_features.append(fname)

    result = {
        "descriptors": descriptors,
        "outlier_features": outlier_features,
        "high_variance_features": high_variance_features,
        "skewed_features": skewed_features,
        "feature_ranges": feature_ranges,
        "n_samples": n_samples,
        "n_features": n_features,
    }

    if verbose:
        print(f"\n{'='*70}")
        print(f"DESCRIPTOR DISTRIBUTION ANALYSIS")
        print(f"{'='*70}")
        print(f"Samples: {n_samples} | Features: {n_features}")
        print(f"\nOutlier Features (beyond {lower_percentile:.1f}-{upper_percentile:.1f}%): {len(outlier_features)}")
        if outlier_features:
            for fname, counts in list(outlier_features.items())[:5]:
                print(f"  {fname:20s}: {counts['below']:3d} below, {counts['above']:3d} above")
        print(f"\nHigh Variance Features (std > mean): {len(high_variance_features)}")
        if high_variance_features:
            print(f"  {', '.join(high_variance_features[:5])}")
        print(f"\nSkewed Features (|skewness| > 1.0): {len(skewed_features)}")
        if skewed_features:
            print(f"  {', '.join(skewed_features[:5])}")
        print(f"{'='*70}\n")

    return result


def extract_feature_importance_summary(
    importance_dicts: List[Dict[str, float]],
    method: str = "mean",
    top_n: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Aggregate feature importances from multiple models or runs.

    Combines importance scores from multiple models or cross-validation folds
    to identify robust, consistently important features. Useful for ensemble
    stability assessment and feature consensus.

    Args:
        importance_dicts: List of dicts mapping feature names to importance scores.
                         Each dict typically from one model or CV fold.
        method: Aggregation method - "mean", "median", "min", "max", or "std"
        top_n: Return only top N features by aggregated importance. If None, return all.

    Returns:
        Dictionary with keys:
        - feature_rankings: List of (feature_name, aggregated_importance) sorted descending
        - aggregated_importances: Dict of feature -> aggregated importance
        - method: Aggregation method used
        - n_models: Number of models/runs combined
        - robustness: Stability of importance ranks (lower std = more robust)

    Example:
        >>> from pharmatoxai.feature_cleaning import extract_feature_importance_summary
        >>> fold_importances = [fold1_imp, fold2_imp, fold3_imp]
        >>> summary = extract_feature_importance_summary(
        ...     fold_importances, method='mean', top_n=20
        ... )
        >>> print(f"Top features: {summary['feature_rankings'][:5]}")
    """
    if not importance_dicts or len(importance_dicts) == 0:
        raise ValueError("importance_dicts cannot be empty")

    if method not in ["mean", "median", "min", "max", "std"]:
        raise ValueError(
            f"method must be one of ['mean', 'median', 'min', 'max', 'std'], got {method}"
        )

    all_features = set()
    for imp_dict in importance_dicts:
        all_features.update(imp_dict.keys())

    aggregated = {}
    importance_arrays = {}

    for feature in all_features:
        importances_for_feature = [
            imp_dict.get(feature, 0.0) for imp_dict in importance_dicts
        ]
        importance_arrays[feature] = np.array(importances_for_feature)

        if method == "mean":
            aggregated[feature] = float(np.mean(importances_for_feature))
        elif method == "median":
            aggregated[feature] = float(np.median(importances_for_feature))
        elif method == "min":
            aggregated[feature] = float(np.min(importances_for_feature))
        elif method == "max":
            aggregated[feature] = float(np.max(importances_for_feature))
        elif method == "std":
            aggregated[feature] = float(np.std(importances_for_feature))

    ranked = sorted(aggregated.items(), key=lambda x: x[1], reverse=True)

    if top_n is not None:
        ranked = ranked[:top_n]

    if len(ranked) > 0:
        top_features_for_robustness = [
            importance_arrays[feat] for feat, _ in ranked[:min(10, len(ranked))]
        ]
        robustness = float(
            np.mean([np.std(arr) for arr in top_features_for_robustness])
        )
    else:
        robustness = 0.0

    return {
        "feature_rankings": ranked,
        "aggregated_importances": aggregated,
        "method": method,
        "n_models": len(importance_dicts),
        "robustness": robustness,
        "n_features": len(aggregated),
    }
