"""Optional molecular featurization utilities powered by molfeat.

This module is additive and does not replace existing PharmaToxAI featurization
functions. All imports from ``molfeat`` and ``datamol`` are optional and guarded
so existing environments keep working.
"""

from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import pandas as pd
import warnings
from scipy import sparse as sp

from pharmatoxai.featurization import smiles_to_mols as _canonical_smiles_to_mols

try:
    from molfeat.trans import FPVecTransformer, MoleculeTransformer
except ImportError:  # pragma: no cover - dependency optional
    FPVecTransformer = None
    MoleculeTransformer = None

try:
    from molfeat.trans import pretrained as molfeat_pretrained
except ImportError:  # pragma: no cover - dependency optional
    molfeat_pretrained = None


def _require_molfeat() -> None:
    if FPVecTransformer is None or MoleculeTransformer is None:
        raise ImportError(
            "molfeat is not installed. Install optional dependencies with: "
            "pip install molfeat datamol"
        )


def _ensure_smiles_series(smiles_list: Iterable[str] | pd.Series) -> pd.Series:
    if isinstance(smiles_list, pd.Series):
        return smiles_list.copy()
    return pd.Series(list(smiles_list))


def smiles_to_mols(smiles_list: Iterable[str] | pd.Series) -> list[Any | None]:
    """Deprecated wrapper for pharmatoxai.featurization.smiles_to_mols()."""
    warnings.warn(
        "pharmatoxai.molfeat_featurization.smiles_to_mols() is deprecated. "
        "Use pharmatoxai.featurization.smiles_to_mols() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return _canonical_smiles_to_mols(smiles_list)


def _fp_df(array: np.ndarray, prefix: str) -> pd.DataFrame:
    columns = [f"{prefix}_{i}" for i in range(array.shape[1])]
    return pd.DataFrame(array, columns=columns)


def featurize_ecfp_molfeat(
    smiles_list: Iterable[str] | pd.Series,
    radius: int = 2,
    n_bits: int = 2048,
    sparse: bool = False,
):
    """Generate ECFP features using molfeat FPVecTransformer."""
    _require_molfeat()
    transformer = FPVecTransformer(kind="ecfp", length=n_bits, radius=radius)
    feats = transformer.transform(_ensure_smiles_series(smiles_list).fillna(""))
    if sparse:
        return feats if sp.issparse(feats) else sp.csr_matrix(feats)
    feats_arr = feats.toarray() if sp.issparse(feats) else np.asarray(feats)
    return _fp_df(feats_arr, "ECFP")


def featurize_fcfp_molfeat(
    smiles_list: Iterable[str] | pd.Series,
    radius: int = 2,
    n_bits: int = 2048,
    sparse: bool = False,
):
    """Generate FCFP features using molfeat FPVecTransformer."""
    _require_molfeat()
    transformer = FPVecTransformer(kind="fcfp", length=n_bits, radius=radius)
    feats = transformer.transform(_ensure_smiles_series(smiles_list).fillna(""))
    if sparse:
        return feats if sp.issparse(feats) else sp.csr_matrix(feats)
    feats_arr = feats.toarray() if sp.issparse(feats) else np.asarray(feats)
    return _fp_df(feats_arr, "FCFP")


def featurize_maccs_molfeat(
    smiles_list: Iterable[str] | pd.Series,
    sparse: bool = False,
):
    """Generate MACCS features using molfeat FPVecTransformer."""
    _require_molfeat()
    transformer = FPVecTransformer(kind="maccs")
    feats = transformer.transform(_ensure_smiles_series(smiles_list).fillna(""))
    if sparse:
        return feats if sp.issparse(feats) else sp.csr_matrix(feats)
    feats_arr = feats.toarray() if sp.issparse(feats) else np.asarray(feats)
    return _fp_df(feats_arr, "MACCS")


def featurize_rdkit_2d_molfeat(smiles_list: Iterable[str] | pd.Series) -> pd.DataFrame:
    """Generate RDKit 2D descriptors via molfeat MoleculeTransformer."""
    _require_molfeat()
    transformer = MoleculeTransformer(featurizer="desc2D")
    smiles_series = _ensure_smiles_series(smiles_list)
    feats = transformer.transform(smiles_series.fillna(""))
    feats_arr = feats.toarray() if sp.issparse(feats) else np.asarray(feats)

    columns = None
    if hasattr(transformer, "columns"):
        columns = list(transformer.columns)
    elif hasattr(transformer, "feature_names_"):
        columns = list(transformer.feature_names_)
    elif hasattr(transformer, "get_feature_names_out"):
        columns = list(transformer.get_feature_names_out())
    if not columns or len(columns) != feats_arr.shape[1]:
        columns = [f"desc2D_{i}" for i in range(feats_arr.shape[1])]

    return pd.DataFrame(feats_arr, columns=columns, index=smiles_series.index)


def featurize_pharmacophore_2d(smiles_list: Iterable[str] | pd.Series) -> pd.DataFrame:
    """Generate pharmacophore-like 2D descriptors if available in molfeat."""
    _require_molfeat()
    transformer = MoleculeTransformer(featurizer="pharm2D")
    smiles_series = _ensure_smiles_series(smiles_list)
    feats = transformer.transform(smiles_series.fillna(""))
    feats_arr = feats.toarray() if sp.issparse(feats) else np.asarray(feats)
    columns = [f"Pharm2D_{i}" for i in range(feats_arr.shape[1])]
    return pd.DataFrame(feats_arr, columns=columns, index=smiles_series.index)


def combine_feature_blocks(*blocks):
    """Concatenate DataFrames/sparse matrices without forcing sparse->dense."""
    if not blocks:
        raise ValueError("At least one feature block is required.")

    n_rows = None
    for block in blocks:
        rows = block.shape[0]
        if n_rows is None:
            n_rows = rows
        elif rows != n_rows:
            raise ValueError("All feature blocks must have the same number of rows.")

    if all(isinstance(block, pd.DataFrame) for block in blocks):
        return pd.concat(blocks, axis=1)

    if all(sp.issparse(block) for block in blocks):
        return sp.hstack(blocks).tocsr()

    parts = []
    for block in blocks:
        if isinstance(block, pd.DataFrame):
            parts.append(sp.csr_matrix(block.to_numpy()))
        elif sp.issparse(block):
            parts.append(block)
        else:
            raise TypeError("Blocks must be pandas DataFrame or scipy sparse matrices.")
    return sp.hstack(parts).tocsr()


def featurize_chemberta(
    smiles_list: Iterable[str] | pd.Series,
    kind: str = "ChemBERTa-77M-MLM",
    batch_size: int = 32,
    pooling: str = "mean",
) -> pd.DataFrame:
    """Generate ChemBERTa embeddings through molfeat pretrained transformers."""
    if molfeat_pretrained is None:
        raise ImportError(
            "molfeat pretrained module is unavailable. Install with: pip install molfeat datamol"
        )

    transformer_cls = getattr(molfeat_pretrained, "PretrainedHFTransformer", None)
    if transformer_cls is None:
        raise ImportError("PretrainedHFTransformer is not available in this molfeat version.")

    transformer = transformer_cls(kind=kind, pooling=pooling, preload=True)
    smiles_series = _ensure_smiles_series(smiles_list)
    feats = transformer.transform(smiles_series.fillna(""), batch_size=batch_size)
    feats_arr = np.asarray(feats)
    columns = [f"ChemBERTa_{i}" for i in range(feats_arr.shape[1])]
    return pd.DataFrame(feats_arr, columns=columns, index=smiles_series.index)


def featurize_graphormer(
    smiles_list: Iterable[str] | pd.Series,
    kind: str = "pcqm4mv2_graphormer_base",
    pooling: str = "mean",
) -> pd.DataFrame:
    """Generate Graphormer embeddings when graphormer dependencies are available."""
    if molfeat_pretrained is None:
        raise ImportError("molfeat pretrained module is unavailable.")

    transformer_cls = getattr(molfeat_pretrained, "GraphormerTransformer", None)
    if transformer_cls is None:
        raise ImportError("GraphormerTransformer is not available in this molfeat version.")

    try:
        transformer = transformer_cls(kind=kind, pooling=pooling)
    except Exception as exc:
        raise ImportError(
            "Graphormer dependencies are missing. Install graphormer-compatible extras to use this featurizer."
        ) from exc

    smiles_series = _ensure_smiles_series(smiles_list)
    feats = transformer.transform(smiles_series.fillna(""))
    feats_arr = np.asarray(feats)
    columns = [f"Graphormer_{i}" for i in range(feats_arr.shape[1])]
    return pd.DataFrame(feats_arr, columns=columns, index=smiles_series.index)


def available_molfeat_featurizers() -> dict[str, list[str]]:
    """List available featurizers from the installed molfeat version."""
    out = {"fingerprints": [], "descriptors": [], "embeddings": []}

    if FPVecTransformer is not None and hasattr(FPVecTransformer, "AVAILABLE_FPS"):
        out["fingerprints"] = sorted(list(FPVecTransformer.AVAILABLE_FPS))

    if MoleculeTransformer is not None:
        for attr in ("AVAILABLE_FEATURIZERS", "AVAILABLE_DESCRIPTORS"):
            if hasattr(MoleculeTransformer, attr):
                out["descriptors"] = sorted(list(getattr(MoleculeTransformer, attr)))
                break

    if molfeat_pretrained is not None and hasattr(molfeat_pretrained, "__dict__"):
        out["embeddings"] = sorted(
            name
            for name, obj in molfeat_pretrained.__dict__.items()
            if isinstance(name, str) and name.endswith("Transformer") and callable(obj)
        )

    return out

# global universal featurification function
def run_featurization(
    smiles_list: Iterable[str] | pd.Series,
    featurizer: str,
    **kwargs,
) -> pd.DataFrame:
    """Run a specified featurizer by name with given parameters."""
    featurizer_map = {
        "ecfp": featurize_ecfp_molfeat,
        "fcfp": featurize_fcfp_molfeat,
        "maccs": featurize_maccs_molfeat,
        "rdkit_2d": featurize_rdkit_2d_molfeat,
        "pharm2d": featurize_pharmacophore_2d,
        "chemberta": featurize_chemberta,
        "graphormer": featurize_graphormer,
    }
    func = featurizer_map.get(featurizer.lower())
    if func is None:
        raise ValueError(f"Featurizer '{featurizer}' is not recognized. Available: {list(featurizer_map.keys())}")
    return func(smiles_list, **kwargs)
