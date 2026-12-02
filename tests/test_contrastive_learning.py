import pytest

torch = pytest.importorskip("torch")
from pharmatoxai.contrastive_learning import activity_contrastive_loss
from pharmatoxai.nn_models import create_mlp_regressor


def test_triplet_reference():
    y = torch.tensor([0., 0.1, 2., 2.1])
    z = torch.tensor([[0., 0.], [1., 0.], [0., 1.], [2., 2.]], requires_grad=True)
    p = y + 0.5
    total, mse, ranking, count = activity_contrastive_loss(p, y, z)
    terms = []
    for i in range(len(y)):
        for j in range(len(y)):
            for k in range(len(y)):
                if len({i, j, k}) == 3 and abs(y[i]-y[j]) < 0.2 and abs(y[i]-y[k]) >= 1:
                    terms.append((torch.dist(z[i], z[j]) - torch.dist(z[i], z[k])
                                  + abs(y[i]-y[k]) - abs(y[i]-y[j])).relu())
    assert count == len(terms)
    assert torch.allclose(ranking, torch.stack(terms).mean(), atol=1e-6)
    assert torch.allclose(total, mse + 0.1 * ranking)
    total.backward()
    assert torch.isfinite(z.grad).all()


def test_no_triplets_and_zero_alpha():
    y = torch.ones(4)
    z = torch.randn(4, 3)
    for alpha in (0., 0.1):
        total, mse, ranking, count = activity_contrastive_loss(y+1, y, z, alpha=alpha)
        assert count == 0
        assert ranking.item() == 0
        assert total.item() == mse.item() == 1


def test_embedding_api():
    model = create_mlp_regressor(4, hidden_layers=(8, 3), dropout=0).eval()
    x = torch.randn(5, 4)
    p, z = model(x, return_embeddings=True)
    assert z.shape == (5, 3)
    assert torch.allclose(p, model(x))


def test_training_smoke():
    import numpy as np
    from pharmatoxai.nn_training import train_nn_regression
    rng = np.random.default_rng(42)
    x = rng.normal(size=(32, 4))
    y = np.tile([0., 0.1, 2., 2.1], 8)
    result = train_nn_regression(x, y, loss="aca", epochs=2,
                                 batch_size=8, device="cpu", use_amp=False,
                                 use_batch_norm=False, verbose=False)
    assert result["history"]["train_triplets"].sum() > 0
    assert result["training"]["loss"] == "aca"


def test_structural_gate():
    y = torch.tensor([0., 0.1, 2., 2.1])
    z = torch.randn(4, 3, requires_grad=True)
    fp = torch.tensor([[1, 1, 0], [1, 1, 0], [1, 1, 0], [0, 0, 1]])
    total, _, _, count = activity_contrastive_loss(y, y, z, fingerprints=fp)
    assert count == 2
    total.backward()
    assert torch.isfinite(z.grad).all()


def test_morgan_fingerprints():
    from pharmatoxai.contrastive_learning import morgan_fingerprints
    fp = morgan_fingerprints(["CCO", "OCC", "c1ccccc1"])
    assert fp.shape == (3, 2048)
    assert (fp[0] == fp[1]).all()
    with pytest.raises(ValueError):
        morgan_fingerprints(["invalid"])


def test_structural_training_smoke():
    import numpy as np
    from pharmatoxai.nn_training import train_nn_regression
    x = np.random.default_rng(42).normal(size=(32, 4))
    y = np.tile([0., 0.1, 2., 2.1], 8)
    smiles = ["CCO", "CCCO", "CCCCO", "CCCCCO"] * 8
    result = train_nn_regression(x, y, loss="aca", smiles=smiles,
                                 aca_config={"similarity_threshold": 0.1},
                                 epochs=2, batch_size=8, device="cpu",
                                 use_amp=False, use_batch_norm=False, verbose=False)
    assert result["history"]["train_triplets"].sum() > 0
    assert result["training"]["aca_structural"]
