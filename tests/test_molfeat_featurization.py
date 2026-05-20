import importlib.util

import pandas as pd
import pytest
from scipy import sparse as sp

from pharmatoxai.molfeat_featurization import (
    combine_feature_blocks,
    featurize_chemberta,
    featurize_ecfp_molfeat,
    smiles_to_mols,
)


SMILES = ["CCO", "c1ccccc1", "invalid_smiles", None]


def test_smiles_to_mols_handles_invalid_and_nan():
    mols = smiles_to_mols(pd.Series(SMILES))
    assert len(mols) == len(SMILES)
    assert mols[0] is not None
    assert mols[2] is None
    assert mols[3] is None


@pytest.mark.skipif(importlib.util.find_spec("molfeat") is None, reason="molfeat optional")
def test_ecfp_output_shape_dense_and_sparse():
    dense = featurize_ecfp_molfeat(SMILES, n_bits=128, sparse=False)
    sparse_mat = featurize_ecfp_molfeat(SMILES, n_bits=128, sparse=True)

    assert dense.shape == (len(SMILES), 128)
    assert list(dense.columns[:3]) == ["ECFP_0", "ECFP_1", "ECFP_2"]
    assert sp.issparse(sparse_mat)
    assert sparse_mat.shape == (len(SMILES), 128)


def test_combine_feature_blocks_mixed_types():
    df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
    sm = sp.csr_matrix([[0, 1], [1, 0]])

    combined = combine_feature_blocks(df, sm)
    assert sp.issparse(combined)
    assert combined.shape == (2, 4)


@pytest.mark.skipif(importlib.util.find_spec("molfeat") is None, reason="molfeat optional")
def test_chemberta_optional_callable():
    try:
        emb = featurize_chemberta(["CCO"], batch_size=1)
    except Exception:
        pytest.skip("Pretrained ChemBERTa dependencies/model not available in environment")
    assert emb.shape[0] == 1
    assert emb.columns[0].startswith("ChemBERTa_")
