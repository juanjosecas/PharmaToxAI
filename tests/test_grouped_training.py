"""Scaffold/group-aware training uses the same public APIs and isolated folds."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold

import pharmatoxai.training as training
from pharmatoxai.splitting import split_dataset, scaffold_group_keys


@pytest.fixture
def dataset():
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(60, 4)), index=np.arange(100, 160))
    X.columns = ["a", "b", "c", "d"]
    groups = pd.Series(np.repeat(np.arange(15), 4), index=X.index)
    return X, groups


def assert_disjoint(folds, groups):
    for train, valid in folds:
        assert set(groups[train]).isdisjoint(groups[valid])


@pytest.mark.parametrize("search", ["grid", "random"])
def test_grouped_regression_tuning_masks_target_and_records_folds(dataset, monkeypatch, search):
    X, groups = dataset
    y = X["a"].copy()
    y.iloc[3] = np.nan
    monkeypatch.setattr(training, "_get_regression_param_grid", lambda _: {"alpha": [0.1, 1.0]})
    out = training.train_qsar_regression(
        X, y, model_type="ridge", cv=GroupKFold(3), groups=groups,
        tune=True, search=search, n_iter=2, n_jobs=1,
    )
    assert out["training"]["cv_type"] == "GroupKFold"
    assert out["training"]["n_groups"] == 15
    assert out["tuning"]["used"]
    assert_disjoint(out["fold_indices"], groups[y.notna()].to_numpy())
    assert len(out["model"].predict(X)) == len(X)


def test_grouped_classification_nested_search(dataset, monkeypatch):
    X, groups = dataset
    y = pd.Series(np.tile([0, 1, 0, 1], 15), index=X.index)
    X.iloc[3, 0] = np.nan
    monkeypatch.setattr(training, "_make_classifier", lambda *_: LogisticRegression(max_iter=500))
    monkeypatch.setattr(training, "_get_classification_param_grid", lambda _: {"C": [0.1, 1.0]})
    out = training.train_qsar_classification(
        X, y, model_type="logistic", groups=groups, cv=3,
        impute_nan="drop", tune=True, balance_classes=False, n_jobs=1, verbose=False,
    )
    clean = X.notna().all(axis=1)
    assert out["training"]["cv_type"] == "StratifiedGroupKFold"
    assert_disjoint(out["fold_indices"], groups[clean].to_numpy())
    for (train, valid), search in zip(out["fold_indices"], out["cv_details"]["estimator"]):
        # Each search was refit on only the retained training fold.
        train_x = X.loc[clean].iloc[train]
        assert np.isfinite(search.predict(X.loc[clean].iloc[valid])).all()
        assert_disjoint(list(search.cv.split(train_x, y.loc[clean].iloc[train],
                                             groups[clean].iloc[train])),
                        groups[clean].iloc[train].to_numpy())


def test_external_cv_routes_groups_to_inner_search(dataset):
    X, groups = dataset
    search = GridSearchCV(Ridge(), {"alpha": [0.1, 1.0]}, cv=GroupKFold(3))
    result = training.validate_qsar_external_cv(
        search, X, X["a"], groups=groups, cv=3,
        return_estimator=True, n_jobs=1,
    )
    assert_disjoint(result["fold_indices"], groups.to_numpy())
    assert len(result["cv_results"]["estimator"]) == 3
    for (train, _), fitted in zip(result["fold_indices"], result["cv_results"]["estimator"]):
        inner_groups = groups.iloc[train].to_numpy()
        assert_disjoint(list(fitted.cv.split(X.iloc[train], X["a"].iloc[train], inner_groups)), inner_groups)


def test_group_errors_are_explicit(dataset):
    X, groups = dataset
    with pytest.raises(ValueError, match="identical indexes"):
        training.train_qsar_regression(X, X["a"], model_type="ridge", groups=groups[::-1])
    with pytest.raises(ValueError, match="GroupKFold"):
        training.train_qsar_regression(X, X["a"], model_type="ridge", groups=groups, cv=KFold(3))
    with pytest.raises(ValueError, match="overlapping groups"):
        training.validate_qsar_external_cv(Ridge(), X, X["a"], groups=groups, cv=KFold(3, shuffle=True, random_state=42))
    with pytest.raises(ValueError, match="cv_repeats=1"):
        training.train_qsar_regression(X, X["a"], model_type="ridge", groups=groups, cv_repeats=2)


def test_split_dataset_forwards_smiles_for_acyclic_molecules():
    df = pd.DataFrame({
        "SMILES": ["CCO", "CCCO", "c1ccccc1", "Cc1ccccc1", "C1CCCCC1", "CC1CCCCC1"],
        "Scaffold": ["", None, "c1ccccc1", "c1ccccc1", "C1CCCCC1", "C1CCCCC1"],
        "y": np.arange(6, dtype=float),
    })
    groups = scaffold_group_keys(df, "Scaffold", smiles_col="SMILES")
    tr, te, *_ = split_dataset(df, "y", method="scaffold", scaffold_col="Scaffold",
                               smiles_col="SMILES", test_size=0.35)
    assert set(tr).isdisjoint(te)
    assert set(tr) | set(te) == set(df.index)
    assert set(groups.loc[tr]).isdisjoint(groups.loc[te])


def test_existing_cv_wrappers_accept_groups(dataset):
    from joblib import parallel_backend

    X, groups = dataset
    y_class = pd.Series(np.tile([0, 1, 0, 1], 15), index=X.index)
    with parallel_backend("threading", n_jobs=2):
        regression = training.cross_validate_model(
            Ridge(), X, X["a"], groups=groups, cv=3, verbose=0
        )
        classification = training.cross_validate_classification_model(
            LogisticRegression(max_iter=500), X, y_class,
            groups=groups, cv=3, verbose=0,
        )
    assert_disjoint(regression["fold_indices"], groups.to_numpy())
    assert_disjoint(classification["fold_indices"], groups.to_numpy())


def test_workflow_passes_acyclic_safe_groups_to_tuning(monkeypatch):
    """Exercise the real splitter without downloads or expensive featurization."""
    import sys
    from types import ModuleType
    from pharmatoxai.workflows import quick_qsar_workflow

    df = pd.DataFrame({
        "SMILES": ["CCO", "CCCO", "c1ccccc1", "Cc1ccccc1",
                   "C1CCCCC1", "CC1CCCCC1", "c1ccncc1", "Cc1ccncc1",
                   "c1ccoc1", "Cc1ccoc1", "c1ccsc1", "Cc1ccsc1"],
        "y": np.arange(12, dtype=float),
    })
    curation = ModuleType("pharmatoxai.curation")
    curation.standard_smiles = lambda data, **_: data.assign(SMILES_clean=data.SMILES)
    featurization = ModuleType("pharmatoxai.featurization")
    featurization.generate_fingerprints_dataframe = lambda data, **_: data.assign(MorganFP_0=np.arange(len(data)))
    evaluation = ModuleType("pharmatoxai.evaluation")
    evaluation.evaluate_model = lambda model, X, y: {"R2": 0.0, "RMSE": 1.0, "MAE": 1.0, "MAPE": 1.0}
    monkeypatch.setitem(sys.modules, curation.__name__, curation)
    monkeypatch.setitem(sys.modules, featurization.__name__, featurization)
    monkeypatch.setitem(sys.modules, evaluation.__name__, evaluation)
    calls = []

    def capture(X, y, **kwargs):
        assert kwargs["groups"].index.equals(X.index)
        assert kwargs["cv"] <= kwargs["groups"].nunique()
        calls.append(kwargs["groups"])
        return {"model": Ridge().fit(X, y)}

    monkeypatch.setattr(training, "train_qsar_model", capture)
    result = quick_qsar_workflow(df, target_col="y", split_method="scaffold",
                                show_plots=False, verbose=False, tune=True)
    assert calls
    assert len(result["data"]["train_df"]) + len(result["data"]["test_df"]) == len(df)
