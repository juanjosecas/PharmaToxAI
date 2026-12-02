import numpy as np
import pytest
from pharmatoxai.cliff_sampling import AnalogueBatchSampler, scaffold_groups


def test_sampler_coverage_and_reproducibility():
    fp = np.repeat(np.eye(4), 3, axis=0)
    a = list(AnalogueBatchSampler(fp, 3, 42))
    b = list(AnalogueBatchSampler(fp, 3, 42))
    assert a == b
    assert sorted(i for batch in a for i in batch) == list(range(12))
    for batch in a:
        assert np.all(fp[batch] == fp[batch[0]])


def test_scaffold_groups():
    groups = scaffold_groups(["Cc1ccccc1", "Oc1ccccc1", "CCO", "CCC", "C1CCCCC1"])
    assert groups[0] == groups[1]
    assert groups[2] == groups[3]
    assert len(set(groups)) == 3


def test_group_validation():
    pytest.importorskip("torch")
    from pharmatoxai.nn_training import _prepare_nn_internal_validation
    x = np.arange(48, dtype=float).reshape(12, 4)
    y = np.arange(12, dtype=float)
    groups = np.repeat(np.arange(4), 3)
    result = _prepare_nn_internal_validation(
        x, y, manage_nan="median", val_split=0.25,
        random_state=42, stratify=False, groups=groups)
    info = result[-1]
    assert not set(groups[info["indices_train"]]) & set(groups[info["indices_val"]])
    assert len(info["indices_train"]) + len(info["indices_val"]) == len(y)
