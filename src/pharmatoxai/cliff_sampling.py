"""Group validation and structure-directed batching for QSAR."""
import numpy as np


def scaffold_groups(smiles):
    """Murcko groups; all acyclic molecules share a conservative group."""
    from pharmatoxai.scaffold_qsar import scaffold_key
    groups = []
    for i, value in enumerate(smiles):
        kind, key = scaffold_key(value)
        if kind == "INVALID":
            raise ValueError(f"Invalid SMILES at position {i}")
        groups.append(key if kind == "CYCLIC" else "__ACYCLIC__")
    return np.asarray(groups)


class AnalogueBatchSampler:
    """Visit every training row once per epoch, grouping nearest analogues.

    Greedy seed-based Tanimoto ranking; no target labels are used.
    Memory O(NF), worst-case time O(N²F / batch_size).
    """
    def __init__(self, fingerprints, batch_size, random_state=42):
        self.fp = np.asarray(fingerprints, dtype=np.float32)
        if self.fp.ndim != 2 or not np.isin(self.fp, [0, 1]).all():
            raise ValueError("Expected binary fingerprint matrix")
        if batch_size < 2 or not len(self.fp):
            raise ValueError("Need nonempty fingerprints and batch_size >= 2")
        self.batch_size = int(batch_size)
        self.rng = np.random.default_rng(random_state)
        self.sizes = self.fp.sum(axis=1)

    def __len__(self):
        return (len(self.fp) + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        remaining = self.rng.permutation(len(self.fp))
        while len(remaining):
            anchor = remaining[0]
            inter = self.fp[remaining] @ self.fp[anchor]
            union = self.sizes[remaining] + self.sizes[anchor] - inter
            sim = np.divide(inter, union, out=np.zeros_like(inter), where=union > 0)
            sim[0] = np.inf
            order = np.argsort(-sim, kind="stable")
            selected = order[:self.batch_size]
            batch = remaining[selected].tolist()
            keep = np.ones(len(remaining), dtype=bool)
            keep[selected] = False
            remaining = remaining[keep]
            yield batch
