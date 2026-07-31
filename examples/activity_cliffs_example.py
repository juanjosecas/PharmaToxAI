"""Small offline activity-cliff analysis example."""

from __future__ import annotations

import pandas as pd

from pharmatoxai.activity_cliffs import detect_activity_cliffs
from pharmatoxai.evaluation import evaluate_activity_cliff_predictions
from pharmatoxai.visualization import plot_sas_map


def main() -> dict:
    """Run a minimal deterministic cliff detection and return example outputs."""
    dataset = pd.DataFrame(
        {
            "compound_id": ["tol", "chlorobenzene", "ethylbenzene", "phenol"],
            "smiles": ["Cc1ccccc1", "Clc1ccccc1", "CCc1ccccc1", "Oc1ccccc1"],
            "activity_nM": [1.0, 1000.0, 20.0, 500.0],
            "unit": ["nM"] * 4,
            "assay_id": ["example_assay"] * 4,
        }
    )

    result = detect_activity_cliffs(
        dataset,
        smiles_col="smiles",
        compound_id_col="compound_id",
        activity_col="activity_nM",
        activity_unit_col="unit",
        context_cols=["assay_id"],
        activity_scale="concentration",
        similarity_threshold=0.50,
        pair_mode="both",
        random_state=42,
    )

    prediction_table = result["compounds"][["compound_id", "pactivity"]].copy()
    prediction_table["predicted_activity"] = prediction_table["pactivity"] + [0.1, -0.2, 0.2, -0.1]
    evaluation = evaluate_activity_cliff_predictions(
        prediction_table,
        result["pairs"],
    )

    figure, _ = plot_sas_map(result["pairs"], similarity_threshold=0.50)
    return {
        "detection": result,
        "evaluation": evaluation,
        "sas_figure": figure,
    }


if __name__ == "__main__":
    main()
