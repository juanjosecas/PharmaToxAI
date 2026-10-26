"""MoleculeNet datasets via optional DeepChem."""
import numpy as np
import pandas as pd

LOADERS = {"esol": "load_delaney", "freesolv": "load_freesolv",
           "lipophilicity": "load_lipo", "bbbp": "load_bbbp",
           "tox21": "load_tox21", "clintox": "load_clintox",
           "sider": "load_sider", "hiv": "load_hiv"}


def load_moleculenet(name, data_dir=None):
    """Return an unsplit dataset, preserving missing labels as NaN."""
    if name.lower() not in LOADERS:
        raise ValueError(f"Unknown dataset {name!r}; supported: {list(LOADERS)}")
    try:
        import deepchem as dc
    except ImportError as exc:
        raise ImportError("Install pharmatoxai[deepchem]") from exc
    kwargs = dict(featurizer="Raw", splitter=None, reload=False)
    if data_dir is not None:
        kwargs["data_dir"] = data_dir
    tasks, datasets, _ = getattr(dc.molnet, LOADERS[name.lower()])(**kwargs)
    frames = []
    for ds in datasets:
        if ds is None or len(ds) == 0:
            continue
        values, weights = np.asarray(ds.y), np.asarray(ds.w)
        if values.ndim == 1:
            values = values[:, None]
        if weights.ndim == 1:
            weights = weights[:, None]
        frame = pd.DataFrame(values, columns=tasks)
        for j, task in enumerate(tasks):
            frame.loc[weights[:, j] == 0, task] = np.nan
        frame.insert(0, "SMILES", list(ds.ids))
        frames.append(frame)
    if not frames:
        raise ValueError("Empty dataset")
    result = pd.concat(frames, ignore_index=True)
    result.attrs.update(source="DeepChem MoleculeNet", dataset=name.lower(), tasks=list(tasks))
    return result
