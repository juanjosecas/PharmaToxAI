import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")
pytest.importorskip("torch_geometric")
from pharmatoxai.graph_featurization import featurize_pyg
from pharmatoxai.nn_training import train_gnn_regression
from pharmatoxai.model_persistence import save_model, load_model
from pharmatoxai.inference import batch_predict


def test_graph_schema():
    graphs = featurize_pyg(["CCO", "[Na+]", "c1ccccc1", "F/C=C/F"])
    for g in graphs:
        assert g.x.shape[1] == 44
        assert g.edge_attr.shape == (g.edge_index.shape[1], 14)
    assert graphs[1].edge_index.shape == (2, 0)
    with pytest.raises(ValueError):
        featurize_pyg([""])


def test_workflow(tmp_path):
    x = pd.DataFrame({"SMILES": ["C"*i+"O" for i in range(1, 17)]})
    y = pd.Series(np.arange(len(x), dtype=float))
    model = train_gnn_regression(x, y, hidden_dim=8, layers=1, epochs=2,
                                batch_size=8, loss="aca")["model"]
    pred = model.predict(x)
    assert np.isfinite(pred).all()
    assert model.transform(x).shape == (len(x), 8)
    model.fit_ad(x, k=3, n_components=2, verbose=False)
    assert len(model.predict_ad(x)) == len(x)
    explanation = model.explain_embeddings(x, x)
    np.testing.assert_allclose(explanation.base_values + explanation.values.sum(1), pred, atol=1e-5)
    atom = model.explain_atoms("CCO")
    assert len(atom["atoms"]) == 3
    save_model(model, x, x.iloc[:2], y, y.iloc[:2],
               output_path=str(tmp_path), model_name="gine")
    path = str(tmp_path / "gine")
    loaded = load_model(path, load_ad_info=True, verbose=False)["model"]
    np.testing.assert_allclose(loaded.predict(x), pred, atol=1e-6)
    np.testing.assert_allclose(batch_predict(path, [x], verbose=False), pred, atol=1e-6)
    pd.testing.assert_frame_equal(loaded.predict_ad(x), model.predict_ad(x))
