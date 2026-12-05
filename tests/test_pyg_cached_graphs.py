"""Cached molecular graphs preserve identity and are never mutated by fitting."""
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch_geometric")
from pharmatoxai.graph_featurization import featurize_pyg
from pharmatoxai.pyg_training import PyGRegressor


def test_cached_graphs_bypass_featurization_and_preserve_labels(monkeypatch):
    graphs = featurize_pyg(["CC", "CO"])
    X = pd.DataFrame({"SMILES": ["CC", "CO"], "graph": graphs})
    def forbidden(*args, **kwargs):
        raise AssertionError("Cached graphs must not be regenerated")
    monkeypatch.setattr("pharmatoxai.graph_featurization.featurize_pyg", forbidden)
    model = PyGRegressor(epochs=1, hidden_dim=8, layers=1, batch_size=2)
    model.fit(X, pd.Series([1., 2.]))
    assert all(g.y is None for g in graphs)
    assert np.isfinite(model.predict(X)).all()
    assert model.transform(X).shape == (2, 8)


def test_cached_graph_identity_mismatch_is_rejected():
    X = pd.DataFrame({"SMILES": ["CO"], "graph": featurize_pyg(["CC"])})
    with pytest.raises(ValueError, match="aligned"):
        PyGRegressor()._graphs(X)


def test_smiles_input_remains_supported():
    assert PyGRegressor()._graphs(["CC"])[0].num_nodes == 2
