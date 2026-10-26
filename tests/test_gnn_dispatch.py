import pandas as pd
import pytest
from unittest.mock import patch
from pharmatoxai.gnn_models import GraphQSARRegressor
from pharmatoxai.training import train_qsar_regression
from pharmatoxai.model_persistence import save_model
from pharmatoxai.inference import batch_predict


def test_training_dispatch():
    X = pd.DataFrame({"SMILES": ["CCO", "CCN"]})
    with patch.object(GraphQSARRegressor, "fit", return_value=None) as fit:
        result = train_qsar_regression(
            X, pd.Series([1., 2.]), model_type="attentivefp",
            tune=False, estimator_kwargs={"epochs": 2})
    assert result["model"].epochs == 2
    fit.assert_called_once()


def test_save_dispatch(tmp_path):
    model = GraphQSARRegressor()
    X = pd.DataFrame({"SMILES": ["CCO"]})
    with patch.object(GraphQSARRegressor, "save", return_value={"model": "ok"}) as save:
        result = save_model(model, X, X, pd.Series([1]), pd.Series([1]),
                            output_path=str(tmp_path), model_name="gnn")
    assert result["model"] == "ok"
    save.assert_called_once_with(str(tmp_path / "gnn"))


def test_batch_dispatch(tmp_path):
    (tmp_path / "gnn_config.json").write_text("{}")
    with patch.object(GraphQSARRegressor, "load", return_value=type("Fake", (), {
        "predict": lambda self, frame: [float(len(frame))]})()):
        results = batch_predict(str(tmp_path), [pd.DataFrame({"SMILES": ["CCO"]})])
    assert list(results) == [1.0]
