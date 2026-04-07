#!/usr/bin/env python
"""
Unit tests for pharmatoxai.database_download.

All HTTP calls are mocked so the tests run without network access.
"""
import json
import os
import sys
import tempfile
import unittest
from io import BytesIO
from unittest.mock import MagicMock, patch


# ── helpers ───────────────────────────────────────────────────────────────────

def _make_url_response(payload, encoding="utf-8"):
    """Return a mock context-manager that yields a response-like object."""
    if isinstance(payload, str):
        raw = payload.encode(encoding)
    elif isinstance(payload, (dict, list)):
        raw = json.dumps(payload).encode(encoding)
    else:
        raw = payload  # already bytes

    mock_response = MagicMock()
    mock_response.read.return_value = raw
    mock_response.__enter__ = MagicMock(return_value=mock_response)
    mock_response.__exit__ = MagicMock(return_value=False)
    return mock_response


# ── PubChem tests ─────────────────────────────────────────────────────────────

class TestFetchPubchemCompoundProperties(unittest.TestCase):

    def _pubchem_property_response(self, cids=(2244,)):
        return {
            "PropertyTable": {
                "Properties": [
                    {
                        "CID": cid,
                        "CanonicalSMILES": "CC(=O)Oc1ccccc1C(=O)O",
                        "MolecularWeight": "180.16",
                        "_query": "aspirin",
                    }
                    for cid in cids
                ]
            }
        }

    def test_returns_dataframe_with_results(self):
        from pharmatoxai.database_download import fetch_pubchem_compound_properties

        response = _make_url_response(self._pubchem_property_response())
        with patch("urllib.request.urlopen", return_value=response):
            df = fetch_pubchem_compound_properties(["aspirin"], request_delay=0)

        self.assertEqual(len(df), 1)
        self.assertIn("CID", df.columns)
        self.assertIn("_query", df.columns)

    def test_empty_identifiers_raises(self):
        from pharmatoxai.database_download import fetch_pubchem_compound_properties

        with self.assertRaises(ValueError):
            fetch_pubchem_compound_properties([])

    def test_invalid_namespace_raises(self):
        from pharmatoxai.database_download import fetch_pubchem_compound_properties

        with self.assertRaises(ValueError):
            fetch_pubchem_compound_properties(["aspirin"], namespace="badns")

    def test_http_error_is_skipped(self):
        from pharmatoxai.database_download import fetch_pubchem_compound_properties
        import urllib.error

        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.HTTPError(None, 404, "Not Found", {}, None),
        ):
            df = fetch_pubchem_compound_properties(["nonexistent_xyz"], request_delay=0)

        self.assertTrue(df.empty)

    def test_custom_properties_used(self):
        from pharmatoxai.database_download import fetch_pubchem_compound_properties

        payload = {
            "PropertyTable": {
                "Properties": [
                    {"CID": 2244, "MolecularWeight": "180.16", "_query": "aspirin"}
                ]
            }
        }
        response = _make_url_response(payload)
        with patch("urllib.request.urlopen", return_value=response):
            df = fetch_pubchem_compound_properties(
                ["aspirin"],
                properties=["MolecularWeight"],
                request_delay=0,
            )

        self.assertIn("MolecularWeight", df.columns)


class TestFetchPubchemBioassay(unittest.TestCase):

    def _assay_response(self):
        return {
            "ActivityTable": {
                "Columns": {
                    "Column": ["SID", "CID", "Bioactivity Outcome"]
                },
                "Row": [
                    {"Cell": ["11111", "2244", "Active"]},
                    {"Cell": ["22222", "5090", "Inactive"]},
                ],
            }
        }

    def test_returns_all_rows(self):
        from pharmatoxai.database_download import fetch_pubchem_bioassay

        response = _make_url_response(self._assay_response())
        with patch("urllib.request.urlopen", return_value=response):
            df = fetch_pubchem_bioassay(1000)

        self.assertEqual(len(df), 2)
        self.assertIn("Bioactivity Outcome", df.columns)

    def test_filters_by_outcome(self):
        from pharmatoxai.database_download import fetch_pubchem_bioassay

        response = _make_url_response(self._assay_response())
        with patch("urllib.request.urlopen", return_value=response):
            df = fetch_pubchem_bioassay(1000, activity_outcome="Active")

        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["Bioactivity Outcome"], "Active")

    def test_invalid_assay_id_raises(self):
        from pharmatoxai.database_download import fetch_pubchem_bioassay

        with self.assertRaises(ValueError):
            fetch_pubchem_bioassay(-1)

        with self.assertRaises(ValueError):
            fetch_pubchem_bioassay(0)

    def test_http_error_raises(self):
        from pharmatoxai.database_download import fetch_pubchem_bioassay
        import urllib.error

        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.HTTPError(None, 404, "Not Found", {}, None),
        ):
            with self.assertRaises(ValueError):
                fetch_pubchem_bioassay(99999999)

    def test_empty_activity_table_returns_empty_df(self):
        from pharmatoxai.database_download import fetch_pubchem_bioassay

        response = _make_url_response({"ActivityTable": {}})
        with patch("urllib.request.urlopen", return_value=response):
            df = fetch_pubchem_bioassay(1000)

        self.assertTrue(df.empty)


class TestSearchPubchemByName(unittest.TestCase):

    def _cid_response(self, cids=(2244,)):
        return {"IdentifierList": {"CID": list(cids)}}

    def _property_response(self):
        return {
            "PropertyTable": {
                "Properties": [
                    {"CID": 2244, "CanonicalSMILES": "CC(=O)Oc1ccccc1C(=O)O"}
                ]
            }
        }

    def test_returns_dataframe(self):
        from pharmatoxai.database_download import search_pubchem_by_name

        cid_resp = _make_url_response(self._cid_response())
        prop_resp = _make_url_response(self._property_response())

        with patch("urllib.request.urlopen", side_effect=[cid_resp, prop_resp]):
            df = search_pubchem_by_name("aspirin", max_records=1)

        self.assertFalse(df.empty)

    def test_empty_name_raises(self):
        from pharmatoxai.database_download import search_pubchem_by_name

        with self.assertRaises(ValueError):
            search_pubchem_by_name("")

    def test_no_cids_raises(self):
        from pharmatoxai.database_download import search_pubchem_by_name

        response = _make_url_response({"IdentifierList": {"CID": []}})
        with patch("urllib.request.urlopen", return_value=response):
            with self.assertRaises(ValueError):
                search_pubchem_by_name("xyz_does_not_exist")


# ── TDC tests ─────────────────────────────────────────────────────────────────

class TestListTdcDatasets(unittest.TestCase):

    def test_returns_non_empty_list(self):
        from pharmatoxai.database_download import list_tdc_datasets

        datasets = list_tdc_datasets()
        self.assertIsInstance(datasets, list)
        self.assertGreater(len(datasets), 0)

    def test_each_entry_has_required_keys(self):
        from pharmatoxai.database_download import list_tdc_datasets

        for entry in list_tdc_datasets():
            self.assertIn("name", entry)
            self.assertIn("category", entry)
            self.assertIn("description", entry)

    def test_known_datasets_present(self):
        from pharmatoxai.database_download import list_tdc_datasets

        names = {d["name"] for d in list_tdc_datasets()}
        for expected in ("caco2_wang", "ames", "herg", "ld50_zhu", "clintox"):
            self.assertIn(expected, names)


class TestFetchTdcDataset(unittest.TestCase):

    def test_raises_import_error_when_pytdc_missing(self):
        from pharmatoxai.database_download import fetch_tdc_dataset

        with patch.dict("sys.modules", {"tdc": None, "tdc.single_pred": None}):
            with self.assertRaises(ImportError):
                fetch_tdc_dataset("ames")

    def test_raises_value_error_for_unknown_dataset(self):
        from pharmatoxai.database_download import fetch_tdc_dataset

        # Patch the import so it succeeds, but use an unknown dataset name.
        mock_tdc = MagicMock()
        with patch.dict("sys.modules", {"tdc": mock_tdc, "tdc.single_pred": mock_tdc}):
            with self.assertRaises(ValueError):
                fetch_tdc_dataset("does_not_exist_xyz")


# ── ZINC tests ────────────────────────────────────────────────────────────────

class TestListZincSubsets(unittest.TestCase):

    def test_returns_list_with_expected_subsets(self):
        from pharmatoxai.database_download import list_zinc_subsets

        subsets = list_zinc_subsets()
        self.assertIsInstance(subsets, list)
        names = {s["name"] for s in subsets}
        self.assertIn("druglike", names)
        self.assertIn("approved", names)

    def test_each_entry_has_name_and_description(self):
        from pharmatoxai.database_download import list_zinc_subsets

        for entry in list_zinc_subsets():
            self.assertIn("name", entry)
            self.assertIn("description", entry)


class TestFetchZincCompounds(unittest.TestCase):

    _CSV = "smiles,zinc_id,mwt,logp,formula\nCCO,ZINC000000000001,46.07,−0.31,C2H6O\n"

    def test_returns_dataframe(self):
        from pharmatoxai.database_download import fetch_zinc_compounds

        response = _make_url_response(self._CSV)
        with patch("urllib.request.urlopen", return_value=response):
            df = fetch_zinc_compounds(subset="druglike", max_records=1)

        self.assertFalse(df.empty)
        self.assertIn("smiles", df.columns)

    def test_invalid_subset_raises(self):
        from pharmatoxai.database_download import fetch_zinc_compounds

        with self.assertRaises(ValueError):
            fetch_zinc_compounds(subset="invalid_subset_xyz")

    def test_http_error_raises(self):
        from pharmatoxai.database_download import fetch_zinc_compounds
        import urllib.error

        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.HTTPError(None, 503, "Service Unavailable", {}, None),
        ):
            with self.assertRaises(ValueError):
                fetch_zinc_compounds(subset="druglike")


class TestFetchZincCompoundById(unittest.TestCase):

    _COMPOUND = {
        "zinc_id": "ZINC000000000001",
        "smiles": "CCO",
        "mwt": 46.07,
    }

    def test_returns_dict(self):
        from pharmatoxai.database_download import fetch_zinc_compound_by_id

        response = _make_url_response(self._COMPOUND)
        with patch("urllib.request.urlopen", return_value=response):
            result = fetch_zinc_compound_by_id("ZINC000000000001")

        self.assertIsInstance(result, dict)
        self.assertIn("zinc_id", result)

    def test_invalid_zinc_id_raises(self):
        from pharmatoxai.database_download import fetch_zinc_compound_by_id

        with self.assertRaises(ValueError):
            fetch_zinc_compound_by_id("NOT_A_ZINC_ID")

    def test_http_error_raises(self):
        from pharmatoxai.database_download import fetch_zinc_compound_by_id
        import urllib.error

        with patch(
            "urllib.request.urlopen",
            side_effect=urllib.error.HTTPError(None, 404, "Not Found", {}, None),
        ):
            with self.assertRaises(ValueError):
                fetch_zinc_compound_by_id("ZINC000000000001")


# ── EPA DSSTox tests ──────────────────────────────────────────────────────────

class TestFetchEpaDsstox(unittest.TestCase):

    _CSV = "DTXSID,CASRN,PREFERRED_NAME,INCHIKEY,SMILES\n" \
           "DTXSID001,50-78-2,Aspirin,BSYNRYMUTXBXSQ-UHFFFAOYSA-N,CC(=O)Oc1ccccc1C(=O)O\n"

    def test_returns_dataframe(self):
        from pharmatoxai.database_download import fetch_epa_dsstox

        response = _make_url_response(self._CSV)
        with patch("urllib.request.urlopen", return_value=response):
            df = fetch_epa_dsstox()

        self.assertFalse(df.empty)
        self.assertIn("DTXSID", df.columns)

    def test_saves_to_path(self):
        from pharmatoxai.database_download import fetch_epa_dsstox

        response = _make_url_response(self._CSV)
        with patch("urllib.request.urlopen", return_value=response):
            with tempfile.NamedTemporaryFile(suffix=".csv", delete=False) as tmp:
                tmp_path = tmp.name
            try:
                df = fetch_epa_dsstox(output_path=tmp_path)
                self.assertTrue(os.path.exists(tmp_path))
                self.assertGreater(os.path.getsize(tmp_path), 0)
            finally:
                os.unlink(tmp_path)

    def test_network_error_raises(self):
        from pharmatoxai.database_download import fetch_epa_dsstox

        with patch(
            "urllib.request.urlopen",
            side_effect=Exception("connection refused"),
        ):
            with self.assertRaises(ValueError):
                fetch_epa_dsstox()


# ── __init__ export tests ─────────────────────────────────────────────────────

class TestInitExports(unittest.TestCase):

    def test_public_functions_importable_from_package(self):
        import pharmatoxai

        expected = [
            "fetch_pubchem_compound_properties",
            "fetch_pubchem_bioassay",
            "search_pubchem_by_name",
            "list_tdc_datasets",
            "fetch_tdc_dataset",
            "list_zinc_subsets",
            "fetch_zinc_compounds",
            "fetch_zinc_compound_by_id",
            "fetch_epa_dsstox",
        ]
        for name in expected:
            func = getattr(pharmatoxai, name)
            self.assertTrue(callable(func) or isinstance(func, dict), name)

    def test_constants_importable_from_package(self):
        import pharmatoxai

        self.assertIsInstance(pharmatoxai.PUBCHEM_DEFAULT_PROPERTIES, list)
        self.assertIsInstance(pharmatoxai.TDC_DATASET_CATALOG, dict)
        self.assertIsInstance(pharmatoxai.ZINC_SUBSETS, dict)


# ─────────────────────────────────────────────────────────────────────────────

def main():
    """Run all database_download unit tests and print a summary."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()

    test_classes = [
        TestFetchPubchemCompoundProperties,
        TestFetchPubchemBioassay,
        TestSearchPubchemByName,
        TestListTdcDatasets,
        TestFetchTdcDataset,
        TestListZincSubsets,
        TestFetchZincCompounds,
        TestFetchZincCompoundById,
        TestFetchEpaDsstox,
        TestInitExports,
    ]

    for cls in test_classes:
        suite.addTests(loader.loadTestsFromTestCase(cls))

    runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout)
    result = runner.run(suite)

    print("\n" + "=" * 70)
    print("TEST SUMMARY")
    print("=" * 70)
    total = result.testsRun
    failures = len(result.failures) + len(result.errors)
    passed = total - failures
    print(f"Tests run:    {total}")
    print(f"Passed:       {passed}")
    print(f"Failed/Error: {failures}")
    print("=" * 70)

    if result.wasSuccessful():
        print("[OK] All database_download tests passed!")
        return 0
    print("[ERROR] Some tests failed!")
    return 1


if __name__ == "__main__":
    sys.exit(main())
