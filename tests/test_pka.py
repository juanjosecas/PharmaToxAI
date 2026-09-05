from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from pharmatoxai.pka import parse_opera_pka_output, pka_features_from_predictions


class TestOperaPkaAdapter(unittest.TestCase):
    def test_parse_and_reorder_opera_output(self):
        raw = pd.DataFrame(
            {
                "Molecule ID": ["PTXAI_00000001", "PTXAI_00000000"],
                "pKa_a_pred": [4.2, np.nan],
                "pKa_b_pred": [np.nan, 9.1],
                "AD_pKa": [1, 0],
                "AD_index_pKa": [0.81, 0.22],
                "Conf_index_pKa": [0.76, 0.31],
            }
        )

        parsed = parse_opera_pka_output(
            raw,
            molecule_ids=["PTXAI_00000000", "PTXAI_00000001"],
        )

        self.assertEqual(parsed.loc[0, "pka_basic"], 9.1)
        self.assertEqual(parsed.loc[1, "pka_acidic"], 4.2)
        self.assertFalse(parsed.loc[0, "pka_in_ad"])
        self.assertTrue(parsed.loc[1, "pka_in_ad"])

    def test_missing_required_prediction_columns_fails(self):
        raw = pd.DataFrame({"Name": ["mol"], "AD_pKa": [1]})
        with self.assertRaisesRegex(ValueError, "required column"):
            parse_opera_pka_output(raw)

    def test_henderson_hasselbalch_features(self):
        predictions = pd.DataFrame(
            {
                "pka_acidic": [7.4],
                "pka_basic": [7.4],
                "pka_in_ad": [True],
            }
        )

        features = pka_features_from_predictions(predictions, ph_values=[7.4])

        self.assertAlmostEqual(features.loc[0, "pka_acid_fraction_ionized_ph_7_4"], 0.5)
        self.assertAlmostEqual(features.loc[0, "pka_base_fraction_ionized_ph_7_4"], 0.5)

    def test_nan_prediction_remains_nan(self):
        predictions = pd.DataFrame({"pka_acidic": [np.nan], "pka_basic": [np.nan]})
        features = pka_features_from_predictions(predictions, ph_values=[7.4])
        self.assertTrue(features.filter(like="fraction_ionized").isna().all().all())


if __name__ == "__main__":
    unittest.main()
