"""NN persistence preserves scaler input format; scheduler avoids deprecated options."""
import warnings

import numpy as np
import pandas as pd
import pytest


def test_plateau_scheduler_reduces_lr_without_deprecated_verbose():
    torch = pytest.importorskip("torch")
    from pharmatoxai.nn_training import _reduce_on_plateau

    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        scheduler = _reduce_on_plateau(optimizer, factor=0.5, patience=0)
        scheduler.step(1.0)
        scheduler.step(2.0)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)
    assert not any("verbose" in str(w.message) for w in caught)


@pytest.mark.parametrize("named_scaler", [False, True])
@pytest.mark.parametrize("output_format", ["default", "pandas"])
def test_save_nn_model_matches_scaler_input_format(tmp_path, named_scaler, output_format):
    pytest.importorskip("torch")
    from sklearn.preprocessing import StandardScaler
    from pharmatoxai.nn_models import create_mlp_regressor
    from pharmatoxai.nn_model_persistence import save_nn_model

    train = pd.DataFrame({"a": [1., 3., 5.], "b": [2., 6., 4.]})
    test = pd.DataFrame({"a": [9.], "b": [12.]})
    scaler = StandardScaler().fit(train if named_scaler else train.to_numpy())
    scaler.set_output(transform=output_format)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        saved = save_nn_model(
            create_mlp_regressor(2, hidden_layers=(4,), use_batch_norm=False),
            train, test, pd.Series([1., 2., 3.]), pd.Series([4.]),
            scaler=scaler, feature_names=list(train.columns),
            output_path=str(tmp_path), model_name="mlp", task_type="regression",
        )
    assert not any("feature names" in str(w.message) for w in caught)
    actual = pd.read_csv(saved["X_test_scaled"])
    expected = (test.to_numpy() - train.mean().to_numpy()) / train.std(ddof=0).to_numpy()
    np.testing.assert_allclose(actual.to_numpy(), expected)
    assert actual.columns.tolist() == train.columns.tolist()
