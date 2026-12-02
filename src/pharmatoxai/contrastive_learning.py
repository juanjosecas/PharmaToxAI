"""Activity-aware metric learning for continuous QSAR targets."""
from math import isfinite


def activity_contrastive_loss(predictions, targets, embeddings, *,
                              alpha=0.1, lower=0.2, upper=1.0,
                              fingerprints=None, similarity_threshold=0.8):
    """MSE plus activity-dependent triplet ranking penalty.

    Thresholds are in target units. Optional binary fingerprints restrict
    both anchor-positive and anchor-negative pairs by Tanimoto similarity.
    Returns total loss, regression loss, ranking loss, triplet count.
    """
    import torch
    from torch.nn import functional as F

    if not all(isfinite(v) for v in (alpha, lower, upper)):
        raise ValueError("Loss parameters must be finite")
    if alpha < 0 or not 0 < lower <= upper:
        raise ValueError("Require alpha >= 0 and 0 < lower <= upper")
    y = targets.reshape(-1).float()
    p = predictions.reshape(-1).float()
    z = embeddings.float()
    if z.ndim != 2 or len(y) != len(p) or len(y) != len(z):
        raise ValueError("Misaligned predictions, targets or embeddings")
    mse = F.mse_loss(p, y)
    zero = mse.new_zeros(())
    if alpha == 0 or len(y) < 3:
        return mse, mse, zero, 0
    dy = (y[:, None] - y[None, :]).abs()
    dz = torch.cdist(z, z)
    positive = (dy < lower) & ~torch.eye(len(y), dtype=torch.bool, device=y.device)
    negative = dy >= upper
    if fingerprints is not None:
        if not 0 <= similarity_threshold <= 1:
            raise ValueError("similarity_threshold must be in [0, 1]")
        fp = fingerprints.to(device=y.device, dtype=torch.float32)
        if fp.ndim != 2 or len(fp) != len(y) or not ((fp == 0) | (fp == 1)).all():
            raise ValueError("Expected aligned binary fingerprints")
        intersection = fp @ fp.T
        union = fp.sum(1)[:, None] + fp.sum(1)[None, :] - intersection
        similar = (union > 0) & (intersection / union.clamp_min(1) >= similarity_threshold)
        positive = positive & similar
        negative = negative & similar
    # Sort negative residuals per anchor and use prefix sums to evaluate
    # all hinge terms without constructing a cubic triplet tensor.
    total = zero
    count = 0
    for i in range(len(y)):
        a = (dz[i] - dy[i])[positive[i]]
        b = (dz[i] - dy[i])[negative[i]]
        if not a.numel() or not b.numel():
            continue
        b = b.sort().values
        prefix = torch.cat((zero.reshape(1), b.cumsum(0)))
        k = torch.searchsorted(b.detach(), a.detach().contiguous())
        total = total + (a * k - prefix[k]).sum()
        count += a.numel() * b.numel()
    ranking = total.clamp_min(0) / count if count else zero
    return mse + alpha * ranking, mse, ranking, count


def morgan_fingerprints(smiles, radius=2, n_bits=2048, use_chirality=True):
    """Generate aligned binary Morgan fingerprints; reject invalid SMILES."""
    import numpy as np
    from rdkit import Chem
    from rdkit.Chem import rdFingerprintGenerator

    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=radius, fpSize=n_bits, includeChirality=use_chirality)
    rows = []
    for i, value in enumerate(smiles):
        mol = Chem.MolFromSmiles(value) if isinstance(value, str) else None
        if mol is None or not mol.GetNumAtoms():
            raise ValueError(f"Invalid SMILES at position {i}")
        rows.append(generator.GetFingerprintAsNumPy(mol))
    return np.asarray(rows, dtype=np.uint8).reshape(-1, n_bits)
