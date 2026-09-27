from __future__ import annotations

import os
import unittest
from unittest.mock import MagicMock, patch

import pandas as pd

from pharmatoxai.read_across import (
    ReadAcrossAPIError,
    WeightedTanimotoReadAcross,
    chembl_similarity_search,
    ctx_chemical_details,
    ctx_rank_analogues,
    pubchem_similarity_search,
    qsar_toolbox_request,
)


def _json_response(payload, status_code=200, headers=None):
    response = MagicMock()
    response.status_code = status_code
    response.ok = 200 <= status_code < 400
    response.headers = headers or {}
    response.text = "" if payload is None else "json"
    response.content = b"" if payload is None else b"json"
    response.json.return_value = payload
    return response


class TestPubChemSimilarity(unittest.TestCase):
    @patch("pharmatoxai.read_across.requests.request")
    def test_returns_cids(self, mock_request):
        mock_request.return_value = _json_response(
            {"IdentifierList": {"CID": [2244, 5161]}}
        )

        df = pubchem_similarity_search(
            "CC(=O)Oc1ccccc1C(=O)O",
            threshold=90,
            max_records=2,
        )

        self.assertEqual(df["CID"].tolist(), [2244, 5161])
        args, kwargs = mock_request.call_args
        self.assertIn("fastsimilarity_2d/smiles", args[1])
        self.assertEqual(kwargs["params"]["Threshold"], 90)
        self.assertEqual(kwargs["params"]["MaxRecords"], 2)

    @patch("pharmatoxai.read_across.requests.request")
    def test_returns_properties_without_second_lookup(self, mock_request):
        mock_request.return_value = _json_response(
            {
                "PropertyTable": {
                    "Properties": [
                        {"CID": 2244, "MolecularWeight": "180.16"},
                    ]
                }
            }
        )

        df = pubchem_similarity_search(
            2244,
            namespace="cid",
            properties=["MolecularWeight"],
        )

        self.assertEqual(len(df), 1)
        self.assertIn("MolecularWeight", df.columns)
        self.assertEqual(mock_request.call_count, 1)

    def test_invalid_threshold_raises(self):
        with self.assertRaises(ValueError):
            pubchem_similarity_search("CC", threshold=101)


class TestChEMBLSimilarity(unittest.TestCase):
    @patch("pharmatoxai.read_across.requests.request")
    def test_returns_molecules(self, mock_request):
        mock_request.return_value = _json_response(
            {
                "molecules": [
                    {
                        "molecule_chembl_id": "CHEMBL25",
                        "similarity": "100",
                    }
                ]
            }
        )

        df = chembl_similarity_search("CHEMBL25", threshold=80)

        self.assertEqual(df.loc[0, "molecule_chembl_id"], "CHEMBL25")
        self.assertEqual(df.loc[0, "similarity"], "100")


class TestCtxWrappers(unittest.TestCase):
    def test_missing_key_raises(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "ccte_api@epa.gov"):
                ctx_chemical_details("DTXSID7020182")

    @patch("pharmatoxai.read_across.requests.request")
    def test_chemical_details_uses_ctx_header_and_projection(self, mock_request):
        mock_request.return_value = _json_response(
            [{"dtxsid": "DTXSID7020182", "smiles": "CCO"}]
        )

        df = ctx_chemical_details(
            "DTXSID7020182",
            projection="chemicalstructure",
            api_key="test-key",
        )

        self.assertEqual(df.loc[0, "dtxsid"], "DTXSID7020182")
        _, kwargs = mock_request.call_args
        self.assertEqual(kwargs["headers"]["x-api-key"], "test-key")
        self.assertEqual(kwargs["params"]["projection"], "chemicalstructure")
        self.assertEqual(kwargs["json"], ["DTXSID7020182"])

    @patch("pharmatoxai.read_across.ctx_chemical_details")
    def test_rank_analogues_sorts_by_tanimoto(self, mock_details):
        mock_details.return_value = pd.DataFrame(
            {
                "dtxsid": ["A", "B"],
                "smiles": ["CCO", "c1ccccc1"],
            }
        )

        df = ctx_rank_analogues(
            "CCO",
            ["A", "B"],
            api_key="test-key",
        )

        self.assertEqual(df.loc[0, "dtxsid"], "A")
        self.assertAlmostEqual(df.loc[0, "tanimoto_similarity"], 1.0)


class TestRequestErrors(unittest.TestCase):
    @patch("pharmatoxai.read_across.requests.request")
    def test_http_error_is_clear(self, mock_request):
        response = _json_response({}, status_code=400)
        response.text = "bad request"
        mock_request.return_value = response

        with self.assertRaisesRegex(ReadAcrossAPIError, "HTTP 400"):
            pubchem_similarity_search("CC")


class TestQsarToolbox(unittest.TestCase):
    @patch("pharmatoxai.read_across.requests.request")
    def test_local_plain_text_response(self, mock_request):
        response = MagicMock()
        response.status_code = 200
        response.ok = True
        response.text = "4.9"
        response.json.side_effect = ValueError("not json")
        mock_request.return_value = response

        result = qsar_toolbox_request(
            "/about/toolbox/version",
            base_url="http://127.0.0.1:51946/api/v6",
        )

        self.assertEqual(result, "4.9")


class TestWeightedTanimotoReadAcross(unittest.TestCase):
    def setUp(self):
        self.smiles = ["CCO", "CCCO", "CCCCO", "c1ccccc1"]
        self.y = [1.0, 2.0, 3.0, 10.0]

    def test_exact_match_is_recovered_and_explained(self):
        model = WeightedTanimotoReadAcross(
            n_neighbors=3,
            min_similarity=0.2,
            similarity_power=2.0,
        ).fit(self.smiles, self.y)

        pred = model.predict(["CCO"])[0]
        details = model.explain("CCO")

        self.assertAlmostEqual(pred, details.attrs["prediction"])
        self.assertAlmostEqual(details.iloc[0]["tanimoto_similarity"], 1.0)
        self.assertAlmostEqual(details["weight"].sum(), 1.0)
        self.assertIn("effective_neighbors", details.attrs)
        self.assertIn("local_dispersion", details.attrs)

    def test_prediction_is_similarity_weighted_average(self):
        model = WeightedTanimotoReadAcross(
            n_neighbors=2,
            min_similarity=0.0,
            similarity_power=1.0,
        ).fit(self.smiles[:3], self.y[:3])

        details = model.explain("CCCO")
        expected = float(
            (details["weight"] * details["endpoint"]).sum()
        )
        self.assertAlmostEqual(model.predict(["CCCO"])[0], expected)

    def test_structural_domain_can_abstain(self):
        model = WeightedTanimotoReadAcross(
            n_neighbors=3,
            min_similarity=0.99,
        ).fit(["CCO", "CCCO"], [1.0, 2.0])

        with self.assertRaisesRegex(ValueError, "applicability domain"):
            model.predict(["c1ccccc1"])

    def test_leave_one_out_excludes_self(self):
        model = WeightedTanimotoReadAcross(
            n_neighbors=2,
            min_similarity=0.0,
        ).fit(self.smiles[:3], self.y[:3])

        pred = model.leave_one_out_predict()
        self.assertEqual(pred.shape, (3,))
        self.assertTrue(pd.notna(pred).all())


    def test_integrates_with_existing_split_conformal(self):
        from pharmatoxai.uncertainty import calibrate_regression_uncertainty

        model = WeightedTanimotoReadAcross(
            n_neighbors=3,
            min_similarity=0.0,
        ).fit(["CC", "CCC", "CCCC", "CCCCC"], [1.0, 2.0, 3.0, 4.0])

        artifact = calibrate_regression_uncertainty(
            model,
            ["CCCCCC", "CCCCCCC"],
            [5.0, 6.0],
            method="split_conformal",
            confidence=0.80,
        )

        self.assertEqual(artifact["method"], "split_conformal")
        self.assertGreaterEqual(artifact["half_width"], 0.0)

    def test_invalid_target_smiles_raises(self):
        model = WeightedTanimotoReadAcross().fit(["CCO", "CCCO"], [1.0, 2.0])
        with self.assertRaisesRegex(ValueError, "Invalid SMILES"):
            model.predict(["not-a-smiles"])


if __name__ == "__main__":
    unittest.main()
