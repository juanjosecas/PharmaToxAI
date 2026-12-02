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


def featurize_pyg(smiles):
    """Fixed one-hot atom/bond schema v1; preserve row and RDKit atom order."""
    import torch
    from rdkit import Chem
    from torch_geometric.data import Data

    def onehot(value, choices):
        return [float(value == c) for c in choices] + [float(value not in choices)]

    graphs = []
    for i, s in enumerate(smiles):
        mol = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if mol is None or not mol.GetNumAtoms():
            raise ValueError(f"Invalid or empty SMILES at position {i}")
        nodes = []
        for a in mol.GetAtoms():
            nodes.append(onehot(a.GetAtomicNum(), [1,5,6,7,8,9,14,15,16,17,35,53])
                         + onehot(a.GetDegree(), list(range(6)))
                         + onehot(a.GetFormalCharge(), [-2,-1,0,1,2])
                         + onehot(str(a.GetHybridization()), ["SP","SP2","SP3","SP3D","SP3D2"])
                         + onehot(a.GetTotalNumHs(), list(range(5)))
                         + onehot(a.GetProp("_CIPCode") if a.HasProp("_CIPCode") else "", ["","R","S"])
                         + [float(a.GetIsAromatic()), float(a.IsInRing())])
        edges, attrs = [], []
        for b in mol.GetBonds():
            u, v = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            feat = (onehot(str(b.GetBondType()), ["SINGLE","DOUBLE","TRIPLE","AROMATIC"])
                    + onehot(str(b.GetStereo()), ["STEREONONE","STEREOANY","STEREOZ","STEREOE","STEREOCIS","STEREOTRANS"])
                    + [float(b.GetIsConjugated()), float(b.IsInRing())])
            edges.extend([(u,v),(v,u)])
            attrs.extend([feat,feat])
        graphs.append(Data(x=torch.tensor(nodes, dtype=torch.float32),
                           edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1,2).T.contiguous(),
                           edge_attr=torch.tensor(attrs, dtype=torch.float32).reshape(-1,14),
                           smiles=s))
    return graphs
