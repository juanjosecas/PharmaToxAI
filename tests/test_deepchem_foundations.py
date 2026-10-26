import pandas as pd
import pytest
from pharmatoxai.benchmarks import benchmark_qsar
from pharmatoxai.moleculenet import load_moleculenet


def test_unknown_dataset():
    with pytest.raises(ValueError):
        load_moleculenet("invalid")


def test_baseline():
    df = pd.DataFrame({"SMILES": ["CCO","CCN","CCC","CCCl","CCBr","CCCC",
                                  "CCCO","CCCN","CC(C)O","CC(C)C"],
                       "y": list(range(10))})
    first = benchmark_qsar(df, "y", split="random")
    second = benchmark_qsar(df, "y", split="random")
    pd.testing.assert_frame_equal(first, second)


def test_graphs():
    pytest.importorskip("deepchem")
    from pharmatoxai.graph_featurization import featurize_graphs
    assert len(featurize_graphs(["CCO", "CCN"])) == 2
    with pytest.raises(ValueError):
        featurize_graphs(["invalid"])
