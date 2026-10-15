import numpy as np
import pytest

from pharmatoxai.transformer_featurization import MolecularTransformer


def test_invalid_smiles_before_model_download():
    pytest.importorskip("rdkit")
    with pytest.raises(ValueError, match="Invalid SMILES"):
        MolecularTransformer().transform(["not_a_smiles"])


def test_sklearn_params():
    model = MolecularTransformer(batch_size=4)
    assert model.get_params()["batch_size"] == 4
    assert model.set_params(batch_size=8).batch_size == 8


def test_cnn_shapes_and_mask():
    torch = pytest.importorskip("torch")
    from pharmatoxai.transformer_cnn import MolecularTokenCNN

    model = MolecularTokenCNN(embedding_dim=16, channels=8)
    x = torch.randn(3, 7, 16)
    mask = torch.ones(3, 7, dtype=torch.bool)
    mask[:, -2:] = False
    assert model(x, mask).shape == (3, 1)
    with pytest.raises(ValueError):
        model(x, mask[:, :-1])
