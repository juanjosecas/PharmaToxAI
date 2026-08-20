"""
Single-file persistence helpers for complete PharmaToxAI models.

This module adds a small wrapper around the existing model_persistence machinery
so a complete saved experiment can be distributed as one self-contained pickle
file instead of a directory plus sidecar files.

The bundle contains the fitted model, train/test matrices and targets, optional
original dataframes, scaler, CV results, applicability-domain artifacts, metrics,
metadata, and the original serialized files produced by save_model().

Only load bundle files from trusted sources: pickle can execute arbitrary Python
code during deserialization.
"""

from __future__ import annotations

import os
import tempfile
from datetime import datetime
from typing import Any, Dict, Optional

import pandas as pd

from pharmatoxai.model_persistence import (
    load_model_package,
    save_model,
    save_model_package,
)


def save_model_bundle(
    model: Any,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    train_df: Optional[pd.DataFrame] = None,
    test_df: Optional[pd.DataFrame] = None,
    output_path: str = "saved_models",
    model_name: Optional[str] = None,
    bundle_path: Optional[str] = None,
    scaler: Any = None,
    cv_results: Optional[Dict] = None,
    ad_flags: Optional[pd.DataFrame] = None,
    ad_thresholds: Optional[Dict] = None,
    ad_artifacts: Optional[Dict] = None,
    metrics: Optional[Dict[str, Any]] = None,
    feature_names: Optional[list] = None,
    metadata: Optional[Dict[str, Any]] = None,
    task_type: Optional[str] = None,
    feature_generator: Any = None,
) -> str:
    """
    Save a complete PharmaToxAI experiment as one self-contained ``.pkl`` file.

    This is intentionally a thin wrapper around ``save_model()`` and
    ``save_model_package()``. The normal persistence code remains the single
    source of truth; an intermediate model directory is created in a temporary
    location and removed automatically after the bundle is written.

    Parameters are largely the same as ``save_model()`` for the persisted components.

    Additional parameters
    ---------------------
    output_path : str
        Directory where the bundle is written when ``bundle_path`` is not provided.
    model_name : str
        Name used for metadata and the intermediate directory produced by ``save_model()``.
    bundle_path : str
        Optional explicit output filename; must end with ``.pkl`` or ``.pickle``.
    Returns
    -------
    str
        Path to the generated self-contained pickle bundle.

    Example
    -------
    >>> path = save_model_bundle(
    ...     model,
    ...     X_train,
    ...     X_test,
    ...     y_train,
    ...     y_test,
    ...     model_name="tox_model",
    ...     metrics=metrics,
    ...     ad_artifacts=ad_artifacts,
    ... )
    >>> loaded = load_model_bundle(path)
    >>> predictions = loaded["model"].predict(loaded["X_test"])
    """
    if model_name is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_name = f"model_{timestamp}"

    if bundle_path is None:
        os.makedirs(output_path, exist_ok=True)
        bundle_path = os.path.join(output_path, f"{model_name}.pkl")
    else:
        bundle_path = os.path.abspath(bundle_path)
        bundle_dir = os.path.dirname(bundle_path)
        if bundle_dir:
            os.makedirs(bundle_dir, exist_ok=True)

    if not bundle_path.lower().endswith((".pkl", ".pickle")):
        raise ValueError("bundle_path must end in '.pkl' or '.pickle'.")

    with tempfile.TemporaryDirectory(prefix="pharmatoxai_bundle_") as tmpdir:
        save_model(
            model=model,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            train_df=train_df,
            test_df=test_df,
            output_path=tmpdir,
            model_name=model_name,
            scaler=scaler,
            cv_results=cv_results,
            ad_flags=ad_flags,
            ad_thresholds=ad_thresholds,
            ad_artifacts=ad_artifacts,
            metrics=metrics,
            feature_names=feature_names,
            metadata=metadata,
            compress=False,
            portable_package=False,
            task_type=task_type,
            feature_generator=feature_generator,
        )

        model_dir = os.path.join(tmpdir, model_name)
        save_model_package(
            model_path=model_dir,
            package_path=bundle_path,
            verbose=False,
        )

    return bundle_path


def load_model_bundle(
    bundle_path: str,
    extract_to: Optional[str] = None,
    load_data: bool = True,
    load_scaler: bool = True,
    load_cv_results: bool = True,
    load_ad_info: bool = True,
    load_metrics: bool = True,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Load a self-contained bundle created by ``save_model_bundle()``.

    The returned dictionary follows the same structure as ``load_model()``.
    ``extract_to`` is optional and restores the original sidecar files when a
    directory representation is useful for inspection or legacy workflows.
    """
    return load_model_package(
        package_path=bundle_path,
        extract_to=extract_to,
        load_data=load_data,
        load_scaler=load_scaler,
        load_cv_results=load_cv_results,
        load_ad_info=load_ad_info,
        load_metrics=load_metrics,
        verbose=verbose,
    )
