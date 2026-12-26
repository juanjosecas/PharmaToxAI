import json
import os
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from pharmatoxai.model_persistence import save_model


def _fitted_model():
    rng = np.random.default_rng(42)
    X_train = pd.DataFrame(rng.normal(size=(24, 4)), columns=list("abcd"))
    X_test = pd.DataFrame(rng.normal(size=(8, 4)), columns=list("abcd"))
    y_train = pd.Series(rng.normal(size=len(X_train)))
    y_test = pd.Series(rng.normal(size=len(X_test)))
    model = RandomForestRegressor(n_estimators=5, random_state=42).fit(X_train, y_train)
    return model, X_train, X_test, y_train, y_test


def test_save_model_default_does_not_export_onnx(tmp_path):
    model, X_train, X_test, y_train, y_test = _fitted_model()

    with patch("pharmatoxai.model_persistence._export_model_onnx") as export:
        saved = save_model(
            model=model,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            output_path=str(tmp_path),
            model_name="native_only",
            task_type="regression",
        )

    export.assert_not_called()
    assert os.path.exists(saved["model"])
    assert "onnx" not in saved
    with open(tmp_path / "native_only" / "metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)
    assert metadata["has_onnx"] is False
    assert metadata["onnx"] is None


def test_save_model_onnx_is_additive_and_portable(tmp_path):
    model, X_train, X_test, y_train, y_test = _fitted_model()
    scaler = StandardScaler().fit(X_train)

    def fake_export(**kwargs):
        with open(kwargs["output_path"], "wb") as f:
            f.write(b"fake-onnx")
        return {
            "path": "model.onnx",
            "format": "onnx",
            "input_dtype": "float32",
            "n_features": X_train.shape[1],
            "feature_names": list(X_train.columns),
            "target_opset": None,
            "opsets": {"ai.onnx": 18},
            "includes_external_scaler": True,
            "exported_estimator_class": "Pipeline",
        }

    with patch(
        "pharmatoxai.model_persistence._export_model_onnx",
        side_effect=fake_export,
    ) as export:
        saved = save_model(
            model=model,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            output_path=str(tmp_path),
            model_name="with_onnx",
            task_type="regression",
            scaler=scaler,
            output_format="onnx",
        )

    assert os.path.exists(saved["model"])
    assert os.path.exists(saved["onnx"])
    assert export.call_args.kwargs["scaler"] is scaler

    with open(tmp_path / "with_onnx" / "metadata.json", encoding="utf-8") as f:
        metadata = json.load(f)
    assert metadata["has_onnx"] is True
    assert metadata["onnx"]["path"] == "model.onnx"
    assert metadata["onnx"]["includes_external_scaler"] is True


def test_save_model_rejects_unknown_output_format(tmp_path):
    model, X_train, X_test, y_train, y_test = _fitted_model()

    with pytest.raises(ValueError, match="output_format"):
        save_model(
            model=model,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            output_path=str(tmp_path),
            model_name="bad_format",
            task_type="regression",
            output_format="js",
        )

def test_portable_model_retains_full_input_and_rfe_lineage(tmp_path):
    from sklearn.feature_selection import RFE, VarianceThreshold
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import Pipeline
    from pharmatoxai.model_persistence import load_model_package

    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(32, 17)), columns=[f"d{i}" for i in range(17)])
    X["d0"] = 1
    y = X["d1"] + X["d2"]
    model = Pipeline([("variance", VarianceThreshold()),
                      ("rfe", RFE(Ridge(), n_features_to_select=10)),
                      ("estimator", Ridge())]).fit(X.iloc[:24], y.iloc[:24])
    package = tmp_path / "rfe.pkl"
    source = X.assign(identifier=[f"{i:04d}" for i in range(len(X))], endpoint=y)
    save_model(model, X.iloc[:24], X.iloc[24:], y.iloc[:24], y.iloc[24:],
               train_df=source.iloc[:24], test_df=source.iloc[24:],
               output_path=str(tmp_path), model_name="rfe", feature_names=list(X),
               task_type="regression", portable_package=True, package_path=package)
    restored = load_model_package(str(package), verbose=False)
    metadata = restored["metadata"]
    expected = X.columns[model.named_steps["variance"].get_support()][model.named_steps["rfe"].get_support()].tolist()
    assert metadata["input_features_required_by_pipeline"] == list(X)
    assert metadata["output_features_after_selection"] == expected
    assert metadata["removed_features_after_selection"] == [name for name in X if name not in expected]
    assert metadata["featureSchema"]["steps"][0]["removedFeatures"] == ["d0"]
    assert metadata["featureSchema"]["steps"][1]["kind"] == "RFE"
    assert len(metadata["featureSchema"]["selectedFeatures"]) == 10
    pd.testing.assert_frame_equal(restored["train_df"], source.iloc[:24])
    pd.testing.assert_frame_equal(restored["test_df"], source.iloc[24:])
    pd.testing.assert_frame_equal(restored["X_test"], X.iloc[24:])
    pd.testing.assert_series_equal(restored["y_train"], y.iloc[:24])
    np.testing.assert_allclose(restored["model"].predict(X.iloc[24:]), model.predict(X.iloc[24:]))
