"""Minimal optional molfeat example for notebook/script usage."""

import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from pharmatoxai.molfeat_featurization import (
    combine_feature_blocks,
    featurize_chemberta,
    featurize_ecfp_molfeat,
    featurize_rdkit_2d_molfeat,
)

smiles = pd.Series(["CCO", "CCN", "c1ccccc1", "CC(=O)O"])
y = pd.Series([0.1, 0.2, 0.3, 0.4])

try:
    # 1) ECFP dense
    X_ecfp = featurize_ecfp_molfeat(smiles, n_bits=256, sparse=False)

    # 2) RDKit 2D descriptors via molfeat
    X_desc = featurize_rdkit_2d_molfeat(smiles)

    # 3) Concatenate descriptor blocks
    X_combined = combine_feature_blocks(X_ecfp, X_desc)

    # 4) Sparse fingerprints for LightGBM/XGBoost/sklearn sparse workflows
    X_sparse = featurize_ecfp_molfeat(smiles, n_bits=1024, sparse=True)

    model = RandomForestRegressor(n_estimators=20, random_state=42)
    model.fit(X_combined, y)
    print("RandomForest trained on combined optional molfeat features")
    print("Sparse matrix shape for LightGBM/XGBoost/sklearn:", X_sparse.shape)
except ImportError as exc:
    print(
        "molfeat-dependent steps skipped: install molfeat to run ECFP and RDKit 2D featurization.",
        exc,
    )

# 5) Optional pretrained embeddings (not used by default)
try:
    X_chemberta = featurize_chemberta(smiles, batch_size=2, pooling="mean")
    print("ChemBERTa shape:", X_chemberta.shape)
except Exception as exc:
    print("ChemBERTa optional step skipped:", exc)
