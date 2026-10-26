"""Optional graph features from DeepChem."""
def featurize_graphs(smiles, method="molgraphconv", use_edges=True):
    """Return aligned DeepChem GraphData objects; fail on invalid molecules."""
    try:
        import deepchem as dc
        from rdkit import Chem
    except ImportError as exc:
        raise ImportError("Install pharmatoxai[deepchem]") from exc
    items = list(smiles)
    invalid = [i for i, s in enumerate(items)
               if not isinstance(s, str) or Chem.MolFromSmiles(s) is None]
    if invalid:
        raise ValueError(f"Invalid SMILES at positions {invalid}")
    if method == "molgraphconv":
        featurizer = dc.feat.MolGraphConvFeaturizer(use_edges=use_edges)
    elif method == "dmpnn":
        featurizer = dc.feat.DMPNNFeaturizer()
    else:
        raise ValueError("method must be 'molgraphconv' or 'dmpnn'")
    if not items:
        return []
    graphs = featurizer.featurize(items)
    if len(graphs) != len(items) or any(not hasattr(g, "node_features") for g in graphs):
        raise ValueError("Graph featurization failed; output alignment not preserved")
    return list(graphs)
