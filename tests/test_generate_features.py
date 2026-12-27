"""Tests for the public molecular feature entry point.

Mock optional backends so dispatch and alignment can be tested offline.
The RDKit smoke test uses actual chemical features when RDKit is installed.
"""
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd

from pharmatoxai import generate_features
from pharmatoxai import featurization as feat


class TestGenerateFeatures(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame(
            {"smi": ["CCO", "CC", "c1ccccc1"], "target": [4., 2., 1.]},
            index=[10, 10, 4],
        )
        self.original = self.data.copy(deep=True)

    def fake_mols(self, items):
        return [None if s == "INVALID" else SimpleNamespace(GetNumAtoms=lambda: 2)
                for s in items]

    def fake_legacy(self, df, smiles_col, **kw):
        return df.assign(value=[1., 2., 3.])

    def test_legacy_alignment_and_prefixes(self):
        with patch.object(feat, "smiles_to_mols", self.fake_mols), \
             patch.object(feat, "calculate_descriptors_dataframe", self.fake_legacy), \
             patch.object(feat, "generate_fingerprints_dataframe", self.fake_legacy):
            X = generate_features(self.data, ["rdkit2d", "morgan"], smiles_col="smi")
            combined = generate_features(
                self.data, ["rdkit2d", "morgan"], smiles_col="smi", include_input=True
            )
        self.assertEqual(list(X.columns), ["rdkit2d__value", "morgan__value"])
        self.assertEqual(X.index.tolist(), [10, 10, 4])
        np.testing.assert_equal(X.to_numpy(), [[1., 1.], [2., 2.], [3., 3.]])
        pd.testing.assert_frame_equal(combined[self.data.columns], self.original)
        pd.testing.assert_frame_equal(self.data, self.original)

    def test_molfeat_dispatch_batch_and_kwargs(self):
        with patch.object(feat, "smiles_to_mols", self.fake_mols), \
             patch("pharmatoxai.molfeat_featurization.run_featurization") as run:
            run.return_value = pd.DataFrame({"ECFP_0": [0, 1, 0]})
            X = generate_features(self.data, "ecfp", smiles_col="smi",
                                  backend_options={"ecfp": {"n_bits": 64}})
            args, kwargs = run.call_args
            self.assertEqual(args[0].tolist(), self.data.smi.tolist())
            self.assertEqual(args[1], "ecfp")
            self.assertEqual(kwargs, {"n_bits": 64})
        self.assertEqual(list(X.columns), ["ecfp__ECFP_0"])

    def test_transformer_pooled_and_tokens(self):
        with patch.object(feat, "smiles_to_mols", self.fake_mols), \
             patch("pharmatoxai.transformer_featurization.MolecularTransformer") as cls:
            encoder = cls.return_value
            encoder.output = "pooled"
            encoder.transform.return_value = np.arange(6).reshape(3, 2)
            encoder.get_feature_names_out.return_value = ["a", "b"]
            X = generate_features(self.data, "chemberta", smiles_col="smi",
                                  backend_options={"chemberta": {"device": "cpu"}})
            cls.assert_called_once_with(device="cpu")
            self.assertEqual(X.shape, (3, 2))
            encoder.output = "tokens"
            encoder.transform_with_mask.return_value = (
                np.zeros((3, 5, 2)), np.ones((3, 5), dtype=bool)
            )
            blocks = generate_features(self.data, "transformer", smiles_col="smi",
                                       backend_options={"transformer": {"output": "tokens"}},
                                       output="blocks")
            self.assertEqual(blocks["transformer"][0].shape, (3, 5, 2))

    def test_graphs_as_blocks(self):
        with patch.object(feat, "smiles_to_mols", self.fake_mols), \
             patch("pharmatoxai.graph_featurization.featurize_pyg", return_value=[1, 2, 3]):
            result = generate_features(self.data, "pyg_graph", smiles_col="smi", output="blocks")
        self.assertEqual(result["pyg_graph"], [1, 2, 3])

    def test_xtb_passes_molecular_context_only(self):
        data = self.data.assign(charge=[0, 1, -1])
        def fake_xtb(df, smiles_col, **kwargs):
            self.assertEqual(list(df.columns), ["__input_smiles__", "__input_charge_col__"])
            self.assertEqual(df[kwargs["charge_col"]].tolist(), [0, 1, -1])
            return df.assign(energy=[-1., -2., -3.], xtb_status="ok")

        with patch.object(feat, "smiles_to_mols", self.fake_mols), \
             patch("pharmatoxai.qm_featurization.calculate_xtb_features_dataframe", fake_xtb):
            X = generate_features(data, "xtb", smiles_col="smi",
                                  backend_options={"xtb": {"charge_col": "charge"}})
        self.assertEqual(list(X.columns), ["xtb__energy"])
        self.assertEqual(X.index.tolist(), [10, 10, 4])

    def test_invalid_input_and_partial_backend(self):
        with self.assertRaisesRegex(ValueError, "Choose backends"):
            generate_features("CCO", "typo")
        with self.assertRaisesRegex(ValueError, "require output"):
            generate_features("CCO", "pyg_graph")
        with patch.object(feat, "smiles_to_mols", self.fake_mols):
            with self.assertRaisesRegex(ValueError, "row positions"):
                generate_features(["CCO", "INVALID"], "morgan")
            with patch.object(feat, "calculate_descriptors_dataframe",
                              lambda df, *args, **kwargs: df.iloc[:1].assign(a=1)):
                with self.assertRaisesRegex(RuntimeError, "one row per molecule"):
                    generate_features(self.data, "rdkit2d", smiles_col="smi")
            with patch.object(feat, "calculate_padel_dataframe",
                              lambda df, *args, **kwargs: df.copy()):
                with self.assertRaisesRegex(RuntimeError, "No features"):
                    generate_features(self.data, "padel", smiles_col="smi")

    @unittest.skipUnless(importlib.util.find_spec("rdkit"), "RDKit not installed")
    def test_real_rdkit_fingerprints(self):
        X = generate_features(
            self.data, ["rdkit2d", "rdkit_full", "rdkit_custom", "morgan", "maccs"],
            smiles_col="smi", backend_options={"morgan": {"n_bits": 64}},
        )
        self.assertEqual(X.index.tolist(), [10, 10, 4])
        self.assertEqual(X.filter(like="morgan__").shape[1], 64)
        self.assertEqual(X.filter(like="maccs__").shape[1], 167)
        self.assertTrue(X.columns.is_unique)
        expected = feat.generate_morgan_fingerprints("CCO", n_bits=64)
        np.testing.assert_array_equal(X.filter(like="morgan__").iloc[0], expected)


if __name__ == "__main__":
    unittest.main()
