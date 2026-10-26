"""Untuned molecular QSAR baselines with reproducible split."""
import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def benchmark_qsar(df, target_col, smiles_col="SMILES",
                   models=("random_forest", "extra_trees"),
                   split="scaffold", test_size=0.2, random_state=42):
    """Regression baselines using 2048-bit radius-2 Morgan fingerprints."""
    data = df[[smiles_col, target_col]].dropna().drop_duplicates(subset=[smiles_col])
    mols = [Chem.MolFromSmiles(s) if isinstance(s, str) else None for s in data[smiles_col]]
    if any(m is None for m in mols):
        raise ValueError("Invalid SMILES")
    if len(mols) < 5:
        raise ValueError("Need at least five molecules")
    fp = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    X = np.array([fp.GetFingerprintAsNumPy(m) for m in mols])
    y = pd.to_numeric(data[target_col], errors="raise").to_numpy(dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("Nonfinite targets")
    if split == "scaffold":
        scaffolds = [MurckoScaffold.MurckoScaffoldSmiles(mol=m) for m in mols]
        groups = [s or f"acyclic_{i}" for i, s in enumerate(scaffolds)]
        tr, te = next(GroupShuffleSplit(n_splits=1, test_size=test_size,
                                        random_state=random_state).split(X, y, groups))
    elif split == "random":
        tr, te = train_test_split(np.arange(len(y)), test_size=test_size,
                                  random_state=random_state)
    else:
        raise ValueError("split must be scaffold or random")
    registry = {"random_forest": RandomForestRegressor,
                "extra_trees": ExtraTreesRegressor}
    rows = []
    for name in models:
        if name == "xgboost":
            from xgboost import XGBRegressor
            cls = XGBRegressor
        else:
            if name not in registry:
                raise ValueError(f"Unknown model: {name}")
            cls = registry[name]
        model = cls(n_estimators=200, random_state=random_state, n_jobs=-1)
        model.fit(X[tr], y[tr])
        prediction = model.predict(X[te])
        rows.append(dict(model=name, split=split, n_train=len(tr), n_test=len(te),
                         seed=random_state, mae=mean_absolute_error(y[te], prediction),
                         rmse=np.sqrt(mean_squared_error(y[te], prediction)),
                         r2=r2_score(y[te], prediction)))
    return pd.DataFrame(rows)
