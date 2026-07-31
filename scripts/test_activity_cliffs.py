"""Focused executable tests for the activity-cliff module."""

from __future__ import annotations

import math

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")

from pharmatoxai.activity_cliffs import detect_activity_cliffs, prepare_activity_data
from pharmatoxai.evaluation import evaluate_activity_cliff_predictions
from pharmatoxai.splitting import activity_cliff_split_diagnostics, annotate_activity_cliff_pair_splits
from pharmatoxai.visualization import (
    plot_activity_cliff_distribution,
    plot_activity_cliff_generators,
    plot_activity_cliff_pair_grid,
    plot_cliff_aware_model_performance,
    plot_sali_heatmap,
    plot_sas_map,
    plot_split_landscape_diagnostics,
)


def _dataset() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ["a", "b", "c", "d", "e", "f", "bad", "rep"],
            "smiles": [
                "Cc1ccccc1",
                "Clc1ccccc1",
                "CCc1ccccc1",
                "C[C@H](O)F",
                "C[C@@H](O)F",
                "Oc1ccccc1",
                "invalid",
                "Cc1ccccc1",
            ],
            "activity": [1.0, 1000.0, 10.0, 1.0, 1000.0, 500.0, 10.0, 2.0],
            "unit": ["nM"] * 8,
            "qualifier": ["="] * 8,
            "assay": ["A"] * 8,
        }
    )


def main() -> None:
    """Execute scientific, alignment, plotting, and import assertions."""
    unit_data = pd.DataFrame(
        {"id": ["M", "uM", "nM"], "smiles": ["CC", "CCC", "CCCC"], "activity": [1e-6, 1.0, 1000.0], "unit": ["M", "uM", "nM"]}
    )
    prepared, _, _ = prepare_activity_data(unit_data, "smiles", "id", "activity", "unit")
    assert np.allclose(prepared["pactivity"], 6.0)

    censored = pd.DataFrame({"id": ["x", "y"], "smiles": ["CC", "CCC"], "activity": [10.0, 10.0], "unit": ["nM", "nM"], "q": ["<", ">"]})
    intervals, _, _ = prepare_activity_data(censored, "smiles", "id", "activity", "unit", activity_qualifier_col="q")
    assert intervals.iloc[0]["pactivity_lower"] == 8.0 and math.isinf(intervals.iloc[0]["pactivity_upper"])
    assert math.isinf(intervals.iloc[1]["pactivity_lower"]) and intervals.iloc[1]["pactivity_upper"] == 8.0

    result = detect_activity_cliffs(
        _dataset(), "smiles", "id", "activity", "unit", activity_qualifier_col="qualifier", context_cols=["assay"], similarity_threshold=0.20, sali_epsilon=1e-3
    )
    pairs = result["pairs"]
    assert len(result["rejected"]) == 1
    assert not pairs.duplicated(["context_id", "compound_id_1", "compound_id_2"]).any()
    assert (pairs["compound_id_1"] != pairs["compound_id_2"]).all()
    mmp = pairs[(pairs["compound_id_1"] == "a") & (pairs["compound_id_2"] == "b")].iloc[0]
    assert mmp["is_mmp"] and mmp["pair_class"] == "cliff"
    assert np.isclose(mmp["activity_fold_change"], 10 ** mmp["delta_pactivity"])
    stereo = pairs[(pairs["compound_id_1"] == "d") & (pairs["compound_id_2"] == "e")].iloc[0]
    assert stereo["structural_cliff_class"] == "chirality_cliff"

    annotated = annotate_activity_cliff_pair_splits(pairs, ["a", "c", "d"], ["b", "e", "f"])
    assert set(annotated["pair_split"]).issubset({"Mtrain", "Minter", "Mtest"})
    assert annotated.loc[annotated["is_mcores"], "pair_split"].eq("Mtest").all()
    diagnostics = activity_cliff_split_diagnostics(
        result["compounds"], annotated, ["a", "c", "d"], ["b", "e", "f"]
    )
    assert 0 <= diagnostics["test_to_train_nearest_neighbor_similarity"] <= 1
    assert diagnostics["extended_similarity_available"] is False

    predictions = result["compounds"][["compound_id", "pactivity"]].copy()
    predictions["predicted_activity"] = predictions["pactivity"].fillna(0.0) + 0.1
    evaluation = evaluate_activity_cliff_predictions(predictions, annotated)
    assert evaluation["metrics"]["n_evaluated_pairs"] == len(annotated)
    assert evaluation["metrics"]["pair_delta_mae"] < 1e-12

    figures = [
        plot_sas_map(pairs)[0],
        plot_activity_cliff_distribution(pairs)[0],
        plot_activity_cliff_generators(result["compounds"])[0],
        plot_activity_cliff_pair_grid(pairs, max_pairs=2)[0],
        plot_sali_heatmap(pairs, max_compounds=20)[0],
        plot_cliff_aware_model_performance(evaluation["metrics"])[0],
        plot_split_landscape_diagnostics(pd.DataFrame({"split": ["random"], "train_cliff_prevalence": [0.2], "test_cliff_prevalence": [0.3]}))[0],
    ]
    assert all(figure is not None for figure in figures)
    print("OK: activity-cliff focused tests")


if __name__ == "__main__":
    main()
