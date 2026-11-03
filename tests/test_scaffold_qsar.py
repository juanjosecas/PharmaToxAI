import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from pharmatoxai.scaffold_qsar import ScaffoldAwareQSAR, scaffold_key


def test_scaffold_categories():
    assert scaffold_key("CCO") == ("ACYCLIC", None)
    assert scaffold_key("not_a_smiles")[0] == "INVALID"
    assert scaffold_key("c1ccccc1")[0] == "CYCLIC"


def test_global_fallback_and_local_routing(tmp_path):
    smiles = ["c1ccccc1", "Cc1ccccc1", "Oc1ccccc1", "Nc1ccccc1",
              "C1CCCCC1", "CCO"]
    X = pd.DataFrame({"x": [1., 2., 3., 4., 5., 6.]})
    y = pd.Series([1., 1., 1., 1., 10., 10.])
    model = ScaffoldAwareQSAR(DummyRegressor(strategy="mean"),
                              min_local_samples=3, similarity_threshold=0.0)
    model.fit(X, y, smiles)
    assert len(model.local_models_) == 1
    result = model.predict_with_routing(X, smiles)
    assert (result.loc[:3, "model_used"] == "local").all()
    assert (result.loc[4:, "model_used"] == "global").all()
    assert np.isclose(result.loc[0, "prediction"], 1.0)
    path = tmp_path / "scaffold.joblib"
    model.save(path)
    assert np.allclose(ScaffoldAwareQSAR.load(path).predict(X, smiles),
                       model.predict(X, smiles))


def test_feature_order_validation():
    X = pd.DataFrame({"a": [1., 2.], "b": [3., 4.]})
    model = ScaffoldAwareQSAR(DummyRegressor(), min_local_samples=2)
    model.fit(X, [1., 2.], ["CCO", "CCC"])
    import pytest
    with pytest.raises(ValueError, match="Descriptor"):
        model.predict(X[["b", "a"]], ["CCO", "CCC"])
