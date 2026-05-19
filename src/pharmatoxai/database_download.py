"""
Database download module.

Functions to retrieve compound datasets and bioactivity data from
publicly available chemical databases via their REST APIs or direct downloads.

Supported sources:
- PubChem  (PUG-REST API:  https://pubchem.ncbi.nlm.nih.gov/docs/pug-rest)
- ChEMBL   (chembl_webresource_client)
- TDC      (Therapeutics Data Commons: https://tdcommons.ai)
- ZINC     (ZINC20 REST API: https://zinc.docking.org)
- EPA DSSTox (Figshare: https://epa.figshare.com)

All functions return pandas DataFrames and raise ValueError on failure.
Most direct network requests use Python standard-library modules (urllib, json).
ChEMBL helpers use chembl_webresource_client when called.
"""

import re
import json
import math
import time
import requests
import urllib.error
import urllib.parse
import urllib.request
from calendar import c
from io import StringIO
from typing import Optional Optional

import pandas as pd

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)


# ─── PubChem ─────────────────────────────────────────────────────────────────

_PUBCHEM_BASE_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"

PUBCHEM_DEFAULT_PROPERTIES = [
    "MolecularFormula",
    "MolecularWeight",
    "CanonicalSMILES",
    "IsomericSMILES",
    "IUPACName",
    "XLogP",
    "TPSA",
    "HBondDonorCount",
    "HBondAcceptorCount",
    "RotatableBondCount",
    "HeavyAtomCount",
]


def fetch_pubchem_compound_properties(
    identifiers: list,
    namespace: str = "name",
    properties: Optional[list] = None,
    request_delay: float = 0.2,
) -> pd.DataFrame:
    """
    Fetch compound properties from the PubChem PUG-REST API.

    Queries PubChem for each identifier in turn and collects the returned
    compound property records into a single DataFrame.  Failed individual
    lookups are silently skipped so that one bad entry does not abort the
    whole batch.

    Args:
        identifiers: List of compound identifiers (names, SMILES, CIDs, …).
        namespace: PubChem identifier type.
                   Accepted values: 'name', 'smiles', 'cid', 'inchikey', 'inchi'.
        properties: PubChem property names to retrieve.
                    Uses PUBCHEM_DEFAULT_PROPERTIES when None.
        request_delay: Seconds to wait between successive requests
                       to respect PubChem rate limits (default 0.2 s).

    Returns:
        DataFrame where each row is one PubChem compound record.
        A '_query' column records the original identifier used.
        Returns an empty DataFrame when no records are found.

    Raises:
        ValueError: If identifiers is empty or namespace is not supported.
    """
    if not identifiers:
        raise ValueError("identifiers must not be empty")

    valid_namespaces = {"name", "smiles", "cid", "inchikey", "inchi"}
    if namespace not in valid_namespaces:
        raise ValueError(
            f"namespace must be one of {sorted(valid_namespaces)}, got '{namespace}'"
        )

    if properties is None:
        properties = PUBCHEM_DEFAULT_PROPERTIES

    props_str = ",".join(properties)
    records = []

    for identifier in identifiers:
        encoded = urllib.parse.quote(str(identifier), safe="")
        url = (
            f"{_PUBCHEM_BASE_URL}/compound/{namespace}/{encoded}"
            f"/property/{props_str}/JSON"
        )

        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                data = json.loads(response.read().decode())
            compounds = data.get("PropertyTable", {}).get("Properties", [])
            for compound in compounds:
                compound["_query"] = identifier
                records.append(compound)
        except (urllib.error.HTTPError, urllib.error.URLError):
            # Individual lookup failures are skipped so that one bad
            # identifier does not abort the whole batch.
            pass
        except Exception:
            # Unexpected errors (JSON parse, encoding, …) are also skipped
            # for the same reason: best-effort batch semantics.
            pass

        time.sleep(request_delay)

    if not records:
        return pd.DataFrame(columns=["_query"] + list(properties))

    return pd.DataFrame(records)


def fetch_pubchem_bioassay(
    assay_id: int,
    activity_outcome: Optional[str] = None,
) -> pd.DataFrame:
    """
    Download bioactivity data for a PubChem BioAssay (AID).

    Retrieves all activity records for the given assay from the PubChem
    PUG-REST activities endpoint and returns them as a DataFrame.

    Args:
        assay_id: PubChem Assay ID (positive integer).
        activity_outcome: Optional filter applied after download.
                          Accepted values: 'Active', 'Inactive', 'Inconclusive'.
                          Returns all outcomes when None.

    Returns:
        DataFrame with one row per tested substance.
        Columns depend on the assay but typically include 'SID', 'CID',
        'Bioactivity Outcome', and assay-specific readout columns.
        Returns an empty DataFrame when the assay has no activity records.

    Raises:
        ValueError: If assay_id is not a positive integer, the assay is not
                    found, or the HTTP request fails.
    """
    if not isinstance(assay_id, int) or assay_id <= 0:
        raise ValueError("assay_id must be a positive integer")

    url = f"{_PUBCHEM_BASE_URL}/assay/aid/{assay_id}/activities/JSON"

    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            data = json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        raise ValueError(
            f"PubChem request failed for AID {assay_id}: HTTP {exc.code}"
        ) from exc
    except Exception as exc:
        raise ValueError(
            f"Failed to retrieve PubChem assay {assay_id}: {exc}"
        ) from exc

    activity_table = data.get("ActivityTable", {})
    columns = activity_table.get("Columns", {}).get("Column", [])
    rows = activity_table.get("Row", [])

    if not columns or not rows:
        return pd.DataFrame()

    records = [dict(zip(columns, row.get("Cell", []))) for row in rows]
    df = pd.DataFrame(records)

    if activity_outcome is not None:
        outcome_col = "Bioactivity Outcome"
        if outcome_col in df.columns:
            df = df[df[outcome_col] == activity_outcome].reset_index(drop=True)

    return df


def search_pubchem_by_name(
    name: str,
    max_records: int = 10,
    properties: Optional[list] = None,
) -> pd.DataFrame:
    """
    Search PubChem for compounds by name and return their properties.

    Resolves the name to a list of PubChem CIDs and then fetches the
    requested compound properties for each CID.

    Args:
        name: Compound name to search (e.g. 'aspirin', 'caffeine').
        max_records: Maximum number of matching compounds to return.
        properties: PubChem property names to retrieve.
                    Uses PUBCHEM_DEFAULT_PROPERTIES when None.

    Returns:
        DataFrame with one row per matching compound.

    Raises:
        ValueError: If name is empty, the search request fails, or
                    no compounds are found for the given name.
    """
    if not name:
        raise ValueError("name must not be empty")

    encoded_name = urllib.parse.quote(name, safe="")
    url = (
        f"{_PUBCHEM_BASE_URL}/compound/name/{encoded_name}"
        f"/cids/JSON?MaxRecords={max_records}"
    )

    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            data = json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        raise ValueError(
            f"PubChem name search failed for '{name}': HTTP {exc.code}"
        ) from exc
    except Exception as exc:
        raise ValueError(
            f"PubChem name search failed for '{name}': {exc}"
        ) from exc

    cids = data.get("IdentifierList", {}).get("CID", [])[:max_records]

    if not cids:
        raise ValueError(f"No compounds found for name '{name}'")

    return fetch_pubchem_compound_properties(
        [str(cid) for cid in cids],
        namespace="cid",
        properties=properties,
    )


# ─── ChEMBL ──────────────────────────────────────────────────────────────────

CHEMBL_DPPH_KEYWORDS = [
    "DPPH",
    "diphenylpicrylhydrazyl",
    "2,2-diphenyl-1-picrylhydrazyl",
    "1,1-diphenyl-2-picrylhydrazyl",
    "1,1-diphenyl-2-(2,4,6-trinitrophenyl)hydrazine",
    "radical scavenging",
    "antioxidant capacity",
]

CHEMBL_ACTIVITY_FIELDS = [
    "assay_chembl_id",
    "molecule_chembl_id",
    "relation",
    "standard_relation",
    "standard_type",
    "standard_units",
    "standard_value",
    "type",
    "units",
    "value",
]

CHEMBL_NM_UNIT_FACTORS = {
    "nM": 1.0,
    "uM": 1e3,
    "µM": 1e3,
    "mM": 1e6,
    "pM": 1e-3,
}

CHEMBL_CONCENTRATION_PATTERN = (
    r"(\d+\.?\d*)\s*(uM|µM|mM|nM|pM|µg/mL|mg/mL|µg/ml|mg/ml)"
)

CHEMBL_TIME_PATTERN = (
    r"(\d+\.?\d*)\s*"
    r"(min|mins|h|hr|hrs|hour|hours|d|day|days|week|s|sec|second|secs|seconds)"
)


def _get_chembl_new_client():
    """
    Import ChEMBL lazily so the rest of this module works without it installed.
    """
    try:
        from chembl_webresource_client.new_client import new_client
    except ImportError as exc:
        raise ImportError(
            "chembl_webresource_client is required for ChEMBL downloads. "
            "Install it with:  pip install chembl_webresource_client"
        ) from exc

    return new_client


def _chunk_list(values: list, chunk_size: int) -> list:
    """
    Split a list into smaller lists.
    """
    return [values[i : i + chunk_size] for i in range(0, len(values), chunk_size)]


def search_chembl_assays_by_description(
    keywords: list,
    deduplicate: bool = True,
    include_keyword_column: bool = True,
) -> pd.DataFrame:
    """
    Search ChEMBL assays whose description contains any keyword.

    This is the reusable version of the assay-search logic from the ChEMBL
    notebooks.  It searches one keyword at a time, normalizes the returned
    records, and optionally removes duplicated assay IDs.

    Args:
        keywords: List of text fragments to search in assay descriptions.
                  For DPPH searches use CHEMBL_DPPH_KEYWORDS.
        deduplicate: Drop repeated assay_chembl_id rows when True.
        include_keyword_column: Add a '_query_keyword' column with the keyword
                                that produced the row.

    Returns:
        DataFrame with one row per matching ChEMBL assay.

    Raises:
        ValueError: If keywords is empty.
        ImportError: If chembl_webresource_client is not installed.
    """
    if not keywords:
        raise ValueError("keywords must not be empty")

    new_client = _get_chembl_new_client()
    assay_client = new_client.assay
    records = []

    for keyword in keywords:
        results = list(assay_client.filter(description__icontains=str(keyword)))
        for result in results:
            row = dict(result)
            if include_keyword_column:
                row["_query_keyword"] = keyword
            records.append(row)

    if not records:
        return pd.DataFrame()

    df = pd.json_normalize(records)

    if deduplicate and "assay_chembl_id" in df.columns:
        df = df.drop_duplicates(subset=["assay_chembl_id"]).reset_index(drop=True)

    return df


def add_chembl_assay_description_features(
    df: pd.DataFrame,
    description_col: str = "description",
) -> pd.DataFrame:
    """
    Add concentration and time columns extracted from assay descriptions.

    Adds:
        concentration_value, concentration_unit, time_value, time_unit,
        time_value_min

    Args:
        df: Assay DataFrame containing a text description column.
        description_col: Column with ChEMBL assay descriptions.

    Returns:
        Copy of df with extracted feature columns.

    Raises:
        ValueError: If description_col is missing.
    """
    if description_col not in df.columns:
        raise ValueError(f"'{description_col}' column not found in df")

    out = df.copy()

    concentration = out[description_col].str.extract(
        CHEMBL_CONCENTRATION_PATTERN,
        flags=re.IGNORECASE,
    )
    out["concentration_value"] = pd.to_numeric(concentration[0], errors="coerce")
    out["concentration_unit"] = concentration[1]

    time_values = out[description_col].str.extract(
        CHEMBL_TIME_PATTERN,
        flags=re.IGNORECASE,
    )
    out["time_value"] = pd.to_numeric(time_values[0], errors="coerce")
    out["time_unit"] = time_values[1]
    out["time_value_min"] = _convert_time_to_minutes(
        out["time_value"],
        out["time_unit"],
    )

    return out


def _convert_time_to_minutes(values: pd.Series, units: pd.Series) -> pd.Series:
    """
    Convert common assay time units to minutes.
    """
    factors = {
        "min": 1.0,
        "mins": 1.0,
        "h": 60.0,
        "hr": 60.0,
        "hrs": 60.0,
        "hour": 60.0,
        "hours": 60.0,
        "d": 1440.0,
        "day": 1440.0,
        "days": 1440.0,
        "week": 10080.0,
        "s": 1.0 / 60.0,
        "sec": 1.0 / 60.0,
        "second": 1.0 / 60.0,
        "secs": 1.0 / 60.0,
        "seconds": 1.0 / 60.0,
    }
    unit_factors = units.astype("string").str.lower().map(factors)
    return values * unit_factors


def fetch_chembl_activities_for_assays(
    assay_ids: list,
    fields: Optional[list] = None,
    chunk_size: int = 100,
    require_equal_relation: bool = True,
    require_standard_value: bool = True,
) -> pd.DataFrame:
    """
    Fetch ChEMBL activity records for a list of assay IDs.

    Args:
        assay_ids: List of ChEMBL assay IDs, e.g. ['CHEMBL3873243'].
        fields: Activity fields to retrieve. Uses CHEMBL_ACTIVITY_FIELDS by default.
        chunk_size: Number of assay IDs requested per ChEMBL query.
        require_equal_relation: Keep only standard_relation == '=' when True.
        require_standard_value: Drop missing/non-numeric standard_value rows when True.

    Returns:
        DataFrame with ChEMBL activity records.

    Raises:
        ValueError: If assay_ids is empty or chunk_size is invalid.
        ImportError: If chembl_webresource_client is not installed.
    """
    if not assay_ids:
        raise ValueError("assay_ids must not be empty")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if fields is None:
        fields = CHEMBL_ACTIVITY_FIELDS

    clean_ids = list(
        dict.fromkeys(str(value) for value in assay_ids if pd.notna(value))
    )
    if not clean_ids:
        return pd.DataFrame(columns=fields)

    new_client = _get_chembl_new_client()
    activity_client = new_client.activity
    records = []

    for assay_chunk in _chunk_list(clean_ids, chunk_size):
        activities = activity_client.filter(assay_chembl_id__in=assay_chunk).only(
            fields
        )
        records.extend(dict(activity) for activity in activities)

    if not records:
        return pd.DataFrame(columns=fields)

    df = pd.DataFrame(records)

    if require_equal_relation and "standard_relation" in df.columns:
        df = df[df["standard_relation"] == "="]

    if "standard_value" in df.columns:
        df["standard_value"] = pd.to_numeric(df["standard_value"], errors="coerce")
        if require_standard_value:
            df = df.dropna(subset=["standard_value"])

    return df.reset_index(drop=True)


def add_chembl_nanomolar_values(
    df: pd.DataFrame,
    value_col: str = "standard_value",
    unit_col: str = "standard_units",
    output_col: str = "value_nM",
) -> pd.DataFrame:
    """
    Convert ChEMBL standard activity values to nM.

    Supports nM, uM, µM, mM, and pM.

    Args:
        df: Activity DataFrame.
        value_col: Numeric activity value column.
        unit_col: Activity unit column.
        output_col: Name for the converted nM column.

    Returns:
        Copy of df with output_col added.

    Raises:
        ValueError: If required columns are missing.
    """
    missing = [col for col in [value_col, unit_col] if col not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in df: {missing}")

    out = df.copy()
    factors = out[unit_col].map(CHEMBL_NM_UNIT_FACTORS)
    out[output_col] = pd.to_numeric(out[value_col], errors="coerce") * factors
    return out


def add_chembl_pic50(
    df: pd.DataFrame,
    value_nm_col: str = "value_nM",
    output_col: str = "pIC50",
) -> pd.DataFrame:
    """
    Add pIC50-like values from a nanomolar activity column.

    pIC50 is calculated as -log10(value_nM * 1e-9).

    Args:
        df: DataFrame containing a nanomolar value column.
        value_nm_col: Column with values in nM.
        output_col: Name for the calculated pIC50 column.

    Returns:
        Copy of df with output_col added.

    Raises:
        ValueError: If value_nm_col is missing.
    """
    if value_nm_col not in df.columns:
        raise ValueError(f"'{value_nm_col}' column not found in df")

    out = df.copy()

    def _pic50(value):
        if pd.isna(value) or value <= 0:
            return math.nan
        return -math.log10(value * 1e-9)

    out[output_col] = pd.to_numeric(out[value_nm_col], errors="coerce").map(_pic50)
    return out


def filter_chembl_standard_type(
    df: pd.DataFrame,
    standard_types: list,
    standard_type_col: str = "standard_type",
) -> pd.DataFrame:
    """
    Filter ChEMBL activity rows by standard_type.

    Args:
        df: Activity DataFrame.
        standard_types: Accepted standard_type values, e.g. ['IC50'].
        standard_type_col: Column containing standard_type.

    Returns:
        Filtered DataFrame copy.

    Raises:
        ValueError: If inputs are missing.
    """
    if standard_type_col not in df.columns:
        raise ValueError(f"'{standard_type_col}' column not found in df")
    if not standard_types:
        raise ValueError("standard_types must not be empty")

    return df[df[standard_type_col].isin(standard_types)].copy().reset_index(drop=True)


def fetch_chembl_smiles(
    molecule_ids: list,
    chunk_size: int = 100,
) -> pd.DataFrame:
    """
    Fetch canonical SMILES for ChEMBL molecule IDs.

    Args:
        molecule_ids: List of ChEMBL molecule IDs.
        chunk_size: Number of molecule IDs requested per ChEMBL query.

    Returns:
        DataFrame with molecule_chembl_id and SMILES columns.

    Raises:
        ValueError: If molecule_ids is empty or chunk_size is invalid.
        ImportError: If chembl_webresource_client is not installed.
    """
    if not molecule_ids:
        raise ValueError("molecule_ids must not be empty")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    clean_ids = list(
        dict.fromkeys(str(value) for value in molecule_ids if pd.notna(value))
    )
    if not clean_ids:
        return pd.DataFrame(columns=["molecule_chembl_id", "SMILES"])

    new_client = _get_chembl_new_client()
    molecule_client = new_client.molecule
    records = []

    for molecule_chunk in _chunk_list(clean_ids, chunk_size):
        molecules = molecule_client.filter(molecule_chembl_id__in=molecule_chunk).only(
            ["molecule_chembl_id", "molecule_structures"]
        )
        for molecule in molecules:
            structures = molecule.get("molecule_structures")
            if structures:
                smiles = structures.get("canonical_smiles")
                if smiles:
                    records.append(
                        {
                            "molecule_chembl_id": molecule.get("molecule_chembl_id"),
                            "SMILES": smiles,
                        }
                    )

    if not records:
        return pd.DataFrame(columns=["molecule_chembl_id", "SMILES"])

    return pd.DataFrame(records).drop_duplicates().reset_index(drop=True)


def add_chembl_smiles(
    df: pd.DataFrame,
    molecule_id_col: str = "molecule_chembl_id",
    smiles_col: str = "SMILES",
    drop_missing: bool = True,
    chunk_size: int = 100,
) -> pd.DataFrame:
    """
    Add canonical SMILES to a DataFrame using ChEMBL molecule IDs.

    Args:
        df: DataFrame with a ChEMBL molecule ID column.
        molecule_id_col: Column containing molecule_chembl_id values.
        smiles_col: Output SMILES column name.
        drop_missing: Drop rows where SMILES was not found when True.
        chunk_size: Number of molecule IDs requested per ChEMBL query.

    Returns:
        Copy of df with a SMILES column.

    Raises:
        ValueError: If molecule_id_col is missing.
        ImportError: If chembl_webresource_client is not installed.
    """
    if molecule_id_col not in df.columns:
        raise ValueError(f"'{molecule_id_col}' column not found in df")

    out = df.copy()
    molecule_ids = out[molecule_id_col].dropna().unique().tolist()

    if not molecule_ids:
        out[smiles_col] = pd.NA
        return out.iloc[0:0].copy() if drop_missing else out

    smiles_df = fetch_chembl_smiles(molecule_ids, chunk_size=chunk_size)
    smiles_map = dict(zip(smiles_df["molecule_chembl_id"], smiles_df["SMILES"]))
    out[smiles_col] = out[molecule_id_col].map(smiles_map)

    if drop_missing:
        out = out.dropna(subset=[smiles_col])

    return out.reset_index(drop=True)


def build_chembl_pic50_dataset(
    assays_df: pd.DataFrame,
    standard_types: Optional[list] = None,
    add_smiles: bool = True,
    assay_id_col: str = "assay_chembl_id",
) -> pd.DataFrame:
    """
    Build a pIC50 dataset from an assay table, following the notebook workflow.

    Steps:
        1. Fetch activities for assay_chembl_id values.
        2. Keep selected standard_type values, IC50 by default.
        3. Convert activity values to nM.
        4. Calculate pIC50.
        5. Merge activity rows back to assay metadata.
        6. Optionally add canonical ChEMBL SMILES.

    Args:
        assays_df: DataFrame containing assay_chembl_id values.
        standard_types: Activity types to keep. Defaults to ['IC50'].
        add_smiles: Fetch and add canonical SMILES when True.
        assay_id_col: Assay ID column name.

    Returns:
        DataFrame ready for QSAR work, including pIC50 and optionally SMILES.

    Raises:
        ValueError: If assay_id_col is missing.
        ImportError: If chembl_webresource_client is not installed.
    """
    if assay_id_col not in assays_df.columns:
        raise ValueError(f"'{assay_id_col}' column not found in assays_df")

    if standard_types is None:
        standard_types = ["IC50"]

    assay_ids = assays_df[assay_id_col].dropna().unique().tolist()
    activities = fetch_chembl_activities_for_assays(assay_ids)
    activities = filter_chembl_standard_type(activities, standard_types)
    activities = add_chembl_nanomolar_values(activities)
    activities = add_chembl_pic50(activities)
    activities = activities.dropna(subset=["pIC50"])

    out = assays_df.merge(activities, on=assay_id_col, how="inner")

    if add_smiles:
        out = add_chembl_smiles(out)

    return out.reset_index(drop=True)


# ─── TDC (Therapeutics Data Commons) ─────────────────────────────────────────

TDC_DATASET_CATALOG = {
    "caco2_wang": {
        "category": "ADME",
        "description": "Caco-2 cell effective permeability (Wang et al.)",
    },
    "pampa_ncats": {
        "category": "ADME",
        "description": "PAMPA passive membrane permeability (NCATS)",
    },
    "hia_hou": {
        "category": "ADME",
        "description": "Human intestinal absorption (Hou et al.)",
    },
    "pgp_broccatelli": {
        "category": "ADME",
        "description": "P-glycoprotein inhibition (Broccatelli et al.)",
    },
    "bioavailability_ma": {
        "category": "ADME",
        "description": "Oral bioavailability (Ma et al.)",
    },
    "lipophilicity_astrazeneca": {
        "category": "ADME",
        "description": "Lipophilicity – AstraZeneca",
    },
    "aqueous_solubility_aqsoldb": {
        "category": "ADME",
        "description": "Aqueous solubility – AqSolDB",
    },
    "bbb_martins": {
        "category": "ADME",
        "description": "Blood-brain barrier permeability (Martins et al.)",
    },
    "ppbr_az": {
        "category": "ADME",
        "description": "Plasma protein binding rate – AstraZeneca",
    },
    "vdss_lombardo": {
        "category": "ADME",
        "description": "Volume of distribution at steady state (Lombardo et al.)",
    },
    "cyp2c19_veith": {
        "category": "ADME",
        "description": "CYP2C19 inhibition (Veith et al.)",
    },
    "cyp2d6_veith": {
        "category": "ADME",
        "description": "CYP2D6 inhibition (Veith et al.)",
    },
    "cyp3a4_veith": {
        "category": "ADME",
        "description": "CYP3A4 inhibition (Veith et al.)",
    },
    "cyp1a2_veith": {
        "category": "ADME",
        "description": "CYP1A2 inhibition (Veith et al.)",
    },
    "cyp2c9_veith": {
        "category": "ADME",
        "description": "CYP2C9 inhibition (Veith et al.)",
    },
    "half_life_obach": {
        "category": "ADME",
        "description": "Drug half-life in humans (Obach et al.)",
    },
    "clearance_hepatocyte_az": {
        "category": "ADME",
        "description": "Hepatocyte intrinsic clearance – AstraZeneca",
    },
    "clearance_microsome_az": {
        "category": "ADME",
        "description": "Microsomal intrinsic clearance – AstraZeneca",
    },
    "ld50_zhu": {
        "category": "Toxicity",
        "description": "Acute toxicity LD50 (Zhu et al.)",
    },
    "herg": {
        "category": "Toxicity",
        "description": "hERG potassium-channel blockade",
    },
    "ames": {
        "category": "Toxicity",
        "description": "AMES mutagenicity",
    },
    "dili": {
        "category": "Toxicity",
        "description": "Drug-induced liver injury",
    },
    "skin_reaction": {
        "category": "Toxicity",
        "description": "Clinical skin reaction",
    },
    "carcinogens_lagunin": {
        "category": "Toxicity",
        "description": "Carcinogenicity (Lagunin et al.)",
    },
    "tox21": {
        "category": "Toxicity",
        "description": "Tox21 multi-task toxicity challenge data",
    },
    "clintox": {
        "category": "Toxicity",
        "description": "ClinTox clinical-trial toxicity",
    },
}


def list_tdc_datasets() -> list:
    """
    List all TDC datasets available through fetch_tdc_dataset.

    Returns:
        List of dicts, each with keys 'name', 'category', and 'description'.
    """
    return [
        {"name": name, "category": meta["category"], "description": meta["description"]}
        for name, meta in TDC_DATASET_CATALOG.items()
    ]


def fetch_tdc_dataset(
    dataset_name: str,
    split: Optional[str] = None,
) -> pd.DataFrame:
    """
    Download a dataset from the Therapeutics Data Commons (TDC).

    Requires the PyTDC package.  Install it with:
        pip install PyTDC

    Use list_tdc_datasets() to see all recognized dataset names.

    Args:
        dataset_name: TDC dataset identifier (case-insensitive).
                      Examples: 'caco2_wang', 'ames', 'herg', 'ld50_zhu'.
        split: Optional data partition to return ('train', 'valid', 'test').
               Returns the full dataset when None.

    Returns:
        DataFrame with at least a 'Drug' column (SMILES strings) and a 'Y'
        column (numeric or binary endpoint values).  Additional metadata
        columns depend on the specific dataset.

    Raises:
        ImportError: If the PyTDC package is not installed.
        ValueError: If dataset_name is not in the catalog, the split label is
                    not found, or loading fails for any other reason.
    """
    try:
        from tdc.single_pred import ADME, Tox  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "The PyTDC package is required to download TDC datasets. "
            "Install it with:  pip install PyTDC"
        ) from exc

    dataset_name_lower = dataset_name.lower()

    if dataset_name_lower not in TDC_DATASET_CATALOG:
        available = sorted(TDC_DATASET_CATALOG.keys())
        raise ValueError(
            f"Dataset '{dataset_name}' is not in the catalog. "
            f"Call list_tdc_datasets() to see available names. "
            f"Available: {available}"
        )

    category = TDC_DATASET_CATALOG[dataset_name_lower]["category"]

    try:
        if category == "ADME":
            from tdc.single_pred import ADME as _ADME
            loader = _ADME(name=dataset_name_lower)
        elif category == "Toxicity":
            from tdc.single_pred import Tox as _Tox
            loader = _Tox(name=dataset_name_lower)
        else:
            raise ValueError(f"Unsupported TDC task category: {category}")

        if split is not None:
            splits = loader.get_split()
            if split not in splits:
                raise ValueError(
                    f"Split '{split}' not found. "
                    f"Available splits: {sorted(splits.keys())}"
                )
            return splits[split].reset_index(drop=True)

        return loader.get_data().reset_index(drop=True)

    except (ValueError, ImportError):
        raise
    except Exception as exc:
        raise ValueError(
            f"Failed to load TDC dataset '{dataset_name}': {exc}"
        ) from exc


# ─── ZINC ─────────────────────────────────────────────────────────────────────

_ZINC_BASE_URL = "https://zinc.docking.org"

ZINC_SUBSETS = {
    "druglike": "Drug-like compounds (Lipinski-compliant)",
    "approved": "FDA-approved drugs",
    "in-vivo-only": "Compounds with in-vivo data only",
    "biogenic": "Biogenic compounds (metabolites, natural products)",
    "for-sale": "Commercially available compounds",
    "clean-drug-like": "Clean drug-like subset (no reactive groups)",
    "world": "Entire ZINC database",
}


def list_zinc_subsets() -> list:
    """
    List the ZINC database subsets supported by fetch_zinc_compounds.

    Returns:
        List of dicts with keys 'name' and 'description' for each subset.
    """
    return [
        {"name": name, "description": desc}
        for name, desc in ZINC_SUBSETS.items()
    ]


def fetch_zinc_compounds(
    subset: str = "druglike",
    max_records: int = 1000,
    properties: Optional[list] = None,
) -> pd.DataFrame:
    """
    Download compounds from the ZINC20 database.

    Retrieves up to max_records compounds from the specified ZINC subset
    using the ZINC20 CSV download endpoint.

    Args:
        subset: ZINC subset name.  Use list_zinc_subsets() to see options.
                Default is 'druglike'.
        max_records: Maximum number of compounds to retrieve.
        properties: ZINC field names to include in the result.
                    Defaults to ['smiles', 'zinc_id', 'mwt', 'logp', 'formula']
                    when None.

    Returns:
        DataFrame with one row per compound.  Always includes at least the
        SMILES column when it is available in the selected subset.

    Raises:
        ValueError: If subset is not recognised or the download fails.
    """
    if subset not in ZINC_SUBSETS:
        raise ValueError(
            f"Subset '{subset}' is not recognised. "
            f"Call list_zinc_subsets() to see available subsets."
        )

    if properties is None:
        properties = ["smiles", "zinc_id", "mwt", "logp", "formula"]

    fields_str = "+".join(properties)
    url = (
        f"{_ZINC_BASE_URL}/substances/subsets/{subset}.csv"
        f"?count={max_records}&fields={fields_str}"
    )

    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "PharmaToxAI/0.1"}
        )
        with urllib.request.urlopen(req, timeout=60) as response:
            content = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        raise ValueError(
            f"ZINC request failed for subset '{subset}': HTTP {exc.code}"
        ) from exc
    except Exception as exc:
        raise ValueError(
            f"Failed to download ZINC subset '{subset}': {exc}"
        ) from exc

    try:
        df = pd.read_csv(StringIO(content))
    except Exception as exc:
        raise ValueError(f"Failed to parse ZINC response: {exc}") from exc

    return df.head(max_records).reset_index(drop=True)


def fetch_zinc_compound_by_id(zinc_id: str) -> dict:
    """
    Fetch a single compound from ZINC20 by its ZINC ID.

    Args:
        zinc_id: ZINC compound identifier (e.g. 'ZINC000000000001').
                 Must start with 'ZINC' (case-insensitive).

    Returns:
        Dictionary with compound data as returned by the ZINC JSON endpoint.
        Typical keys include 'smiles', 'zinc_id', 'mwt', 'logp', and 'formula'.

    Raises:
        ValueError: If zinc_id does not start with 'ZINC', the compound is not
                    found, or the HTTP request fails.
    """
    if not zinc_id.upper().startswith("ZINC"):
        raise ValueError(
            "zinc_id must start with 'ZINC' (e.g. 'ZINC000000000001')"
        )

    url = f"{_ZINC_BASE_URL}/substances/{zinc_id.upper()}.json"

    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "PharmaToxAI/0.1"}
        )
        with urllib.request.urlopen(req, timeout=30) as response:
            return json.loads(response.read().decode())
    except urllib.error.HTTPError as exc:
        raise ValueError(
            f"ZINC request failed for ID '{zinc_id}': HTTP {exc.code}"
        ) from exc
    except Exception as exc:
        raise ValueError(
            f"Failed to retrieve ZINC compound '{zinc_id}': {exc}"
        ) from exc


# ─── EPA DSSTox ───────────────────────────────────────────────────────────────

_EPA_DSSTOX_FIGSHARE_URL = "https://figshare.com/ndownloader/files/10970930"


def fetch_epa_dsstox(output_path: Optional[str] = None) -> pd.DataFrame:
    """
    Download the EPA DSSTox chemistry dashboard dataset from Figshare.

    The dataset maps DSSTox substance identifiers (DTXSID) to CAS Registry
    Numbers, chemical names, InChIKeys, and SMILES strings.

    Source:
        https://epa.figshare.com/articles/dataset/
        Chemistry_Dashboard_Data_DSSTox_Identifiers_Mapped_to_CAS_Numbers_and_Names/5588566

    Args:
        output_path: Optional file path to save the downloaded data as CSV.
                     When None the data is returned in memory only.

    Returns:
        DataFrame with EPA DSSTox chemical identity columns.

    Raises:
        ValueError: If the download or CSV parsing fails, or if saving to
                    output_path fails.
    """
    try:
        req = urllib.request.Request(
            _EPA_DSSTOX_FIGSHARE_URL,
            headers={"User-Agent": "PharmaToxAI/0.1"},
        )
        with urllib.request.urlopen(req, timeout=120) as response:
            content = response.read().decode("utf-8", errors="replace")
    except Exception as exc:
        raise ValueError(f"Failed to download EPA DSSTox dataset: {exc}") from exc

    try:
        df = pd.read_csv(StringIO(content))
    except Exception as exc:
        raise ValueError(f"Failed to parse EPA DSSTox data: {exc}") from exc

    if output_path is not None:
        try:
            df.to_csv(output_path, index=False)
        except Exception as exc:
            raise ValueError(
                f"Failed to save EPA DSSTox data to '{output_path}': {exc}"
            ) from exc

    return df


# another code to retrieve SMILES from CAS number using PubChem API, in case the DTXSID-CAS mapping is not complete
BASE_URL = "https://cactus.nci.nih.gov/chemical/structure"


# -----------------------------
# Validación de CAS
# -----------------------------
def is_valid_cas(cas: str) -> bool:
    """
    Verifica formato y checksum del CAS.
    """

    if not re.fullmatch(r"\d{2,7}-\d{2}-\d", cas):
        return False

    digits = cas.replace("-", "")
    check_digit = int(digits[-1])

    body = digits[:-1][::-1]

    total = sum((i + 1) * int(n) for i, n in enumerate(body))

    return total % 10 == check_digit

# -----------------------------
# Request simple con rate limit
# -----------------------------
def cir_request(identifier: str, representation: str, delay=0.25):
    """
    delay=0.25 -> ~4 requests/seg
    """

    time.sleep(delay)

    url = f"{BASE_URL}/{identifier}/{representation}"

    try:
        r = requests.get(url, timeout=15)

        if r.status_code != 200:
            return None

        text = r.text.strip()

        if not text:
            return None

        # NIH devuelve HTML/error raro a veces
        if "Page not found" in text:
            return None

        return text

    except requests.RequestException:
        return None


# -----------------------------
# CAS -> info química
# -----------------------------
def cas_to_info(cas: str, delay=0.25):
    result = {
        "cas": cas,
        "valid_cas": is_valid_cas(cas),
        "smiles": None,
        "iupac_name": None,
        "found": False,
    }

    if not result["valid_cas"]:
        return result

    smiles = cir_request(cas, "smiles", delay)
    iupac = cir_request(cas, "iupac_name", delay)

    result["smiles"] = smiles
    result["iupac_name"] = iupac
    result["found"] = smiles is not None or iupac is not None

    return result


# -----------------------------
# Batch simple
# -----------------------------
def batch_cas_to_info(cas_list, delay=0.25):
    results = []

    for cas in cas_list:
        results.append(cas_to_info(cas, delay))

    return pd.DataFrame(results)


# ─────────────────────────────────────────────────────────────────────────────
# Chemical name ↔ SMILES ↔ CAS conversions
# ─────────────────────────────────────────────────────────────────────────────

def name_to_info(name: str, delay=0.25):
    """
    Convert chemical name to SMILES, CAS, and IUPAC name using NIH CIR.
    
    Args:
        name: Chemical name or synonym.
        delay: Delay between requests in seconds (default 0.25 = ~4 req/sec).
    
    Returns:
        Dictionary with keys: name, smiles, cas, iupac_name, found.
    """
    result = {
        "name": name,
        "smiles": None,
        "cas": None,
        "iupac_name": None,
        "found": False,
    }
    
    if not name or not str(name).strip():
        return result
    
    name_str = str(name).strip()
    
    smiles = cir_request(name_str, "smiles", delay)
    cas = cir_request(name_str, "cas", delay)
    iupac = cir_request(name_str, "iupac_name", delay)
    
    result["smiles"] = smiles
    result["cas"] = cas
    result["iupac_name"] = iupac
    result["found"] = any([smiles, cas, iupac])
    
    return result


def smiles_to_info(smiles: str, delay=0.25):
    """
    Convert SMILES to chemical name (IUPAC), CAS number using NIH CIR.
    
    Args:
        smiles: SMILES string representation.
        delay: Delay between requests in seconds (default 0.25 = ~4 req/sec).
    
    Returns:
        Dictionary with keys: smiles, iupac_name, cas, name, found.
    """
    result = {
        "smiles": smiles,
        "iupac_name": None,
        "cas": None,
        "name": None,
        "found": False,
    }
    
    if not smiles or not str(smiles).strip():
        return result
    
    smiles_str = str(smiles).strip()
    
    iupac = cir_request(smiles_str, "iupac_name", delay)
    cas = cir_request(smiles_str, "cas", delay)
    
    result["iupac_name"] = iupac
    result["cas"] = cas
    result["name"] = iupac  # Use IUPAC as canonical name
    result["found"] = any([iupac, cas])
    
    return result


def batch_name_to_info(name_list, delay=0.25):
    """
    Batch convert chemical names to info dictionaries.
    
    Args:
        name_list: List of chemical names.
        delay: Delay between requests in seconds.
    
    Returns:
        DataFrame with columns: name, smiles, cas, iupac_name, found.
    """
    results = []
    for name in name_list:
        results.append(name_to_info(name, delay))
    return pd.DataFrame(results)


def batch_smiles_to_info(smiles_list, delay=0.25):
    """
    Batch convert SMILES to info dictionaries.
    
    Args:
        smiles_list: List of SMILES strings.
        delay: Delay between requests in seconds.
    
    Returns:
        DataFrame with columns: smiles, iupac_name, cas, name, found.
    """
    results = []
    for smiles in smiles_list:
        results.append(smiles_to_info(smiles, delay))
    return pd.DataFrame(results)


def name_column_to_smiles(df, name_col="name", smiles_col="smiles", delay=0.25):
    """
    Add SMILES column to a DataFrame using chemical names.
    
    Detects and processes only unique names, avoiding redundant API calls.
    NaN, N/A, and empty values are skipped.
    
    Args:
        df: Input DataFrame.
        name_col: Column name containing chemical names.
        smiles_col: Output column name for SMILES strings.
        delay: Delay between requests in seconds (default 0.25 = ~4 req/sec).
    
    Returns:
        Copy of df with smiles_col added. Rows without SMILES will have None.
    """
    import tqdm
    
    df = df.copy()
    
    # Get unique names, removing NaN/None and converting to string
    name_values = df[name_col].dropna().unique().tolist()
    name_values = [str(name).strip() for name in name_values if str(name).strip()]
    
    # Fetch SMILES for unique names
    smiles_map = {}
    for name in tqdm.tqdm(name_values, desc="Fetching SMILES from names"):
        info = name_to_info(name, delay)
        # Only store SMILES if the request was successful
        if info.get("found") and info.get("smiles"):
            smiles_map[name] = info["smiles"]
    
    # Add SMILES column to dataframe
    df[smiles_col] = df[name_col].apply(
        lambda name: smiles_map.get(str(name).strip()) 
                     if pd.notna(name) and str(name).strip()
                     else None
    )
    
    return df


def name_column_to_cas(df, name_col="name", cas_col="cas", delay=0.25):
    """
    Add CAS column to a DataFrame using chemical names.
    
    Detects and processes only unique names, avoiding redundant API calls.
    NaN, N/A, and empty values are skipped.
    
    Args:
        df: Input DataFrame.
        name_col: Column name containing chemical names.
        cas_col: Output column name for CAS numbers.
        delay: Delay between requests in seconds (default 0.25 = ~4 req/sec).
    
    Returns:
        Copy of df with cas_col added. Rows without CAS will have None.
    """
    import tqdm
    
    df = df.copy()
    
    # Get unique names, removing NaN/None and converting to string
    name_values = df[name_col].dropna().unique().tolist()
    name_values = [str(name).strip() for name in name_values if str(name).strip()]
    
    # Fetch CAS for unique names
    cas_map = {}
    for name in tqdm.tqdm(name_values, desc="Fetching CAS from names"):
        info = name_to_info(name, delay)
        # Only store CAS if the request was successful
        if info.get("found") and info.get("cas"):
            cas_map[name] = info["cas"]
    
    # Add CAS column to dataframe
    df[cas_col] = df[name_col].apply(
        lambda name: cas_map.get(str(name).strip()) 
                     if pd.notna(name) and str(name).strip()
                     else None
    )
    
    return df


def smiles_column_to_name(df, smiles_col="smiles", name_col="iupac_name", delay=0.25):
    """
    Add chemical name (IUPAC) column to a DataFrame using SMILES strings.
    
    Detects and processes only unique SMILES, avoiding redundant API calls.
    NaN, N/A, and empty values are skipped.
    
    Args:
        df: Input DataFrame.
        smiles_col: Column name containing SMILES strings.
        name_col: Output column name for IUPAC names.
        delay: Delay between requests in seconds (default 0.25 = ~4 req/sec).
    
    Returns:
        Copy of df with name_col added. Rows without names will have None.
    """
    import tqdm
    
    df = df.copy()
    
    # Get unique SMILES, removing NaN/None and converting to string
    smiles_values = df[smiles_col].dropna().unique().tolist()
    smiles_values = [str(smiles).strip() for smiles in smiles_values if str(smiles).strip()]
    
    # Fetch IUPAC names for unique SMILES
    name_map = {}
    for smiles in tqdm.tqdm(smiles_values, desc="Fetching names from SMILES"):
        info = smiles_to_info(smiles, delay)
        # Only store name if the request was successful
        if info.get("found") and info.get("iupac_name"):
            name_map[smiles] = info["iupac_name"]
    
    # Add name column to dataframe
    df[name_col] = df[smiles_col].apply(
        lambda smiles: name_map.get(str(smiles).strip()) 
                       if pd.notna(smiles) and str(smiles).strip()
                       else None
    )
    
    return df


def smiles_column_to_cas(df, smiles_col="smiles", cas_col="cas", delay=0.25):
    """
    Add CAS column to a DataFrame using SMILES strings.
    
    Detects and processes only unique SMILES, avoiding redundant API calls.
    NaN, N/A, and empty values are skipped.
    
    Args:
        df: Input DataFrame.
        smiles_col: Column name containing SMILES strings.
        cas_col: Output column name for CAS numbers.
        delay: Delay between requests in seconds (default 0.25 = ~4 req/sec).
    
    Returns:
        Copy of df with cas_col added. Rows without CAS will have None.
    """
    import tqdm
    
    df = df.copy()
    
    # Get unique SMILES, removing NaN/None and converting to string
    smiles_values = df[smiles_col].dropna().unique().tolist()
    smiles_values = [str(smiles).strip() for smiles in smiles_values if str(smiles).strip()]
    
    # Fetch CAS for unique SMILES
    cas_map = {}
    for smiles in tqdm.tqdm(smiles_values, desc="Fetching CAS from SMILES"):
        info = smiles_to_info(smiles, delay)
        # Only store CAS if the request was successful
        if info.get("found") and info.get("cas"):
            cas_map[smiles] = info["cas"]
    
    # Add CAS column to dataframe
    df[cas_col] = df[smiles_col].apply(
        lambda smiles: cas_map.get(str(smiles).strip()) 
                       if pd.notna(smiles) and str(smiles).strip()
                       else None
    )
    
    return df


def cas_column_to_smiles(df, cas_col="cas", smiles_col="smiles", delay=0.25):
    """
    Add SMILES column to a DataFrame using CAS numbers.
    
    Only valid CAS numbers (verified with is_valid_cas) are used to fetch SMILES.
    Duplicate CAS numbers are detected and reused to avoid redundant API calls.
    NaN, N/A, and invalid CAS formats are skipped.
    
    Args:
        df: Input DataFrame.
        cas_col: Column name containing CAS numbers.
        smiles_col: Output column name for SMILES strings.
        delay: Delay between requests in seconds (default 0.25 = ~4 req/sec).
    
    Returns:
        Copy of df with smiles_col added. Rows with invalid CAS values will have
        None in the smiles_col.
    """
    import tqdm
    
    df = df.copy()
    
    # Get unique CAS values, removing NaN/None and converting to string
    cas_values = df[cas_col].dropna().unique().tolist()
    cas_values = [str(cas).strip() for cas in cas_values]
    
    # Filter only valid CAS numbers
    valid_cas_values = [cas for cas in cas_values if is_valid_cas(cas)]
    
    # Fetch SMILES only for valid, unique CAS numbers
    smiles_map = {}
    for cas in tqdm.tqdm(valid_cas_values, desc="Fetching SMILES from CAS"):
        info = cas_to_info(cas, delay)
        # Only store SMILES if the request was successful
        if info.get("found") and info.get("smiles"):
            smiles_map[cas] = info["smiles"]
    
    # Add SMILES column to dataframe
    # Only populate SMILES if the CAS is valid and was found
    df[smiles_col] = df[cas_col].apply(
        lambda cas: smiles_map.get(str(cas).strip()) 
                    if pd.notna(cas) and is_valid_cas(str(cas).strip()) 
                    else None
    )
    
    return df



"""
cas_numbers = [
    "50-00-0",
    "64-17-5",
    "123-45-6",   # falso
]

df = batch_cas_to_info(cas_numbers)

print(df)
"""