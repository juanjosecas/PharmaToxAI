# Optional DeepChem foundations

Install in an isolated environment with `pip install -e '.[deepchem]'`.

```python
from pharmatoxai.moleculenet import load_moleculenet
from pharmatoxai.benchmarks import benchmark_qsar
from pharmatoxai.graph_featurization import featurize_graphs

df = load_moleculenet("esol")
target = df.attrs["tasks"][0]
print(benchmark_qsar(df, target_col=target,
                     models=("random_forest", "extra_trees", "xgboost")))
graphs = featurize_graphs(df["SMILES"].head(10))
```

Benchmarks are untuned regression baselines, not MoleculeNet leaderboards.
Scaffold splitting uses groups, with empty scaffolds treated individually.
No DeepChem dependency is loaded by the package core.
