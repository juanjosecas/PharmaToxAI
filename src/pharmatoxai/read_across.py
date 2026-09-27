"""Optional read-across and remote molecular-similarity helpers.

The module is additive and independent from PharmaToxAI core workflows. It uses
only dependencies already present in the project.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Optional, Sequence
from urllib.parse import quote

import numpy as np
import pandas as pd
import requests
from sklearn.base import BaseEstimator, RegressorMixin

_PUBCHEM_BASE = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
_CHEMBL_BASE = "https://www.ebi.ac.uk/chembl/api/data"
_CTX_BASE = "https://comptox.epa.gov/ctx-api"


class ReadAcrossAPIError(RuntimeError):
    """Remote read-across service error."""


def _request_json(
    method: str,
    url: str,
    *,
    provider: str,
    params: Optional[dict[str, Any]] = None,
    json_body: Any = None,
    headers: Optional[dict[str, str]] = None,
    timeout: float = 30.0,
    max_retries: int = 2,
    session: Optional[requests.Session] = None,
) -> Any:
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")

    client = session if session is not None else requests
    retry_codes = {429, 502, 503, 504}

    for attempt in range(max_retries + 1):
        try:
            response = client.request(
                method,
                url,
                params=params,
                json=json_body,
                headers=headers,
                timeout=timeout,
            )
        except requests.Timeout as exc:
            if attempt < max_retries:
                time.sleep(min(2**attempt, 8))
                continue
            raise ReadAcrossAPIError(
                f"{provider} request timed out after {timeout:g} s: {url}"
            ) from exc
        except requests.RequestException as exc:
            raise ReadAcrossAPIError(f"{provider} request failed: {exc}") from exc

        if response.status_code in retry_codes and attempt < max_retries:
            retry_after = response.headers.get("Retry-After")
            try:
                delay = float(retry_after) if retry_after is not None else 2**attempt
            except ValueError:
                delay = 2**attempt
            time.sleep(min(max(delay, 0.0), 30.0))
            continue

        if not response.ok:
            detail = response.text.strip().replace("\n", " ")[:300]
            suffix = f": {detail}" if detail else ""
            raise ReadAcrossAPIError(
                f"{provider} returned HTTP {response.status_code} for {url}{suffix}"
            )
        if not response.content:
            return None
        try:
            return response.json()
        except ValueError as exc:
            raise ReadAcrossAPIError(
                f"{provider} returned a non-JSON response for {url}"
            ) from exc

    raise ReadAcrossAPIError(f"{provider} request failed after retries: {url}")


def _as_list(values: str | Sequence[str], name: str) -> list[str]:
    if isinstance(values, str):
        items = [values.strip()] if values.strip() else []
    else:
        items = [str(value).strip() for value in values if str(value).strip()]
    items = list(dict.fromkeys(items))
    if not items:
        raise ValueError(f"{name} must not be empty")
    return items


def _records(payload: Any) -> list[dict[str, Any]]:
    if payload is None:
        return []
    if isinstance(payload, str):
        if not payload.strip():
            return []
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return [{"value": payload}]
    if isinstance(payload, list):
        return [item if isinstance(item, dict) else {"value": item} for item in payload]
    if isinstance(payload, dict):
        return [payload]
    return [{"value": payload}]


def pubchem_similarity_search(
    query: str | int,
    namespace: str = "smiles",
    threshold: int = 90,
    max_records: int = 100,
    properties: Optional[Sequence[str]] = None,
    timeout: float = 30.0,
    max_retries: int = 2,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    """Search PubChem PUG REST ``fastsimilarity_2d``.

    Args:
        query: Query SMILES or PubChem CID.
        namespace: ``"smiles"`` or ``"cid"``.
        threshold: Server-side Tanimoto cutoff, integer 0-100.
        max_records: Maximum hits returned.
        properties: Optional PubChem property names returned in the same call.
        timeout: Request timeout in seconds.
        max_retries: Retries for timeouts and HTTP 429/502/503/504.
        session: Optional ``requests.Session``.

    Returns:
        DataFrame with CIDs or requested property records. PubChem does not
        return a per-hit similarity score from this endpoint.

    Raises:
        ValueError: Invalid local arguments.
        ReadAcrossAPIError: Network, HTTP, rate-limit, or JSON failure.

    Rate limits:
        PubChem asks automated clients to stay at or below roughly 5 requests/s
        and can return HTTP 503 under load. PUG REST has no key that bypasses
        these limits.

    Example:
        ``pubchem_similarity_search("CC(=O)Oc1ccccc1C(=O)O", threshold=90)``
    """
    if namespace not in {"smiles", "cid"}:
        raise ValueError("namespace must be 'smiles' or 'cid'")
    if not 0 <= threshold <= 100:
        raise ValueError("threshold must be between 0 and 100")
    if max_records <= 0:
        raise ValueError("max_records must be positive")
    if not str(query).strip():
        raise ValueError("query must not be empty")

    encoded = quote(str(query), safe="")
    params = {"Threshold": threshold, "MaxRecords": max_records}

    if properties:
        props = [str(value).strip() for value in properties if str(value).strip()]
        if not props:
            raise ValueError("properties must contain at least one name")
        url = (
            f"{_PUBCHEM_BASE}/compound/fastsimilarity_2d/{namespace}/{encoded}"
            f"/property/{','.join(props)}/JSON"
        )
        payload = _request_json(
            "GET", url, provider="PubChem", params=params, timeout=timeout,
            max_retries=max_retries, session=session,
        )
        found = payload.get("PropertyTable", {}).get("Properties", []) if payload else []
        return pd.DataFrame(found)

    url = f"{_PUBCHEM_BASE}/compound/fastsimilarity_2d/{namespace}/{encoded}/cids/JSON"
    payload = _request_json(
        "GET", url, provider="PubChem", params=params, timeout=timeout,
        max_retries=max_retries, session=session,
    )
    cids = payload.get("IdentifierList", {}).get("CID", []) if payload else []
    return pd.DataFrame({"CID": cids})


def chembl_similarity_search(
    query: str,
    threshold: int = 70,
    max_records: int = 100,
    offset: int = 0,
    timeout: float = 30.0,
    max_retries: int = 2,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    """Search ChEMBL molecules by Tanimoto similarity.

    Args:
        query: SMILES, ChEMBL molecule ID, or InChIKey.
        threshold: Minimum Tanimoto similarity, integer 0-100.
        max_records: Maximum records requested.
        offset: Pagination offset.
        timeout: Request timeout in seconds.
        max_retries: Retries for transient HTTP failures/timeouts.
        session: Optional ``requests.Session``.

    Returns:
        Normalized DataFrame from the ChEMBL ``molecules`` response.

    Rate limits:
        Current ChEMBL documentation does not publish one fixed high-throughput
        quota. Use conservative request rates and honor HTTP 429/Retry-After.

    Example:
        ``chembl_similarity_search("CHEMBL25", threshold=80)``
    """
    if not query or not query.strip():
        raise ValueError("query must not be empty")
    if not 40 <= threshold <= 100:
        raise ValueError("threshold must be between 40 and 100")
    if max_records <= 0 or offset < 0:
        raise ValueError("max_records must be positive and offset must be >= 0")

    url = f"{_CHEMBL_BASE}/similarity/{quote(query, safe='')}/{threshold}.json"
    payload = _request_json(
        "GET", url, provider="ChEMBL",
        params={"limit": max_records, "offset": offset}, timeout=timeout,
        max_retries=max_retries, session=session,
    )
    found = payload.get("molecules", []) if payload else []
    return pd.json_normalize(found) if found else pd.DataFrame()


def chembl_molecule_activities(
    molecule_chembl_id: str,
    max_records: int = 1000,
    timeout: float = 30.0,
    max_retries: int = 2,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    """Fetch ChEMBL bioactivity for one molecule.

    Args:
        molecule_chembl_id: ChEMBL ID, e.g. ``CHEMBL25``.
        max_records: Maximum activity records requested.
        timeout: Request timeout in seconds.
        max_retries: Retries for transient HTTP failures/timeouts.
        session: Optional ``requests.Session``.

    Returns:
        DataFrame of ChEMBL activity records.

    Rate limits:
        No fixed current public high-throughput quota is documented; use
        conservative request rates and honor 429 responses.

    Example:
        ``chembl_molecule_activities("CHEMBL25", max_records=100)``
    """
    if not molecule_chembl_id or not molecule_chembl_id.strip():
        raise ValueError("molecule_chembl_id must not be empty")
    if max_records <= 0:
        raise ValueError("max_records must be positive")

    payload = _request_json(
        "GET", f"{_CHEMBL_BASE}/activity.json", provider="ChEMBL",
        params={"molecule_chembl_id": molecule_chembl_id.strip(), "limit": max_records},
        timeout=timeout, max_retries=max_retries, session=session,
    )
    found = payload.get("activities", []) if payload else []
    return pd.json_normalize(found) if found else pd.DataFrame()


def chembl_beaker_descriptors(smiles: str, descriptor_set: str = "chembl") -> dict[str, Any]:
    """Calculate descriptors with ChEMBL Beaker.

    Args:
        smiles: Input SMILES.
        descriptor_set: ``"chembl"`` for ChEMBL-selected physicochemical
            descriptors or ``"rdkit"`` for all RDKit descriptors exposed by
            Beaker.

    Returns:
        Descriptor dictionary.

    Raises:
        ImportError: ``chembl_webresource_client`` is unavailable.
        ValueError: Invalid input or unexpected response shape.
        ReadAcrossAPIError: Beaker request/conversion failure.

    Rate limits:
        Beaker has no stable published high-throughput quota; avoid tight loops.

    Example:
        ``chembl_beaker_descriptors("CCO", descriptor_set="rdkit")``
    """
    if not smiles or not smiles.strip():
        raise ValueError("smiles must not be empty")
    if descriptor_set not in {"chembl", "rdkit"}:
        raise ValueError("descriptor_set must be 'chembl' or 'rdkit'")
    try:
        from chembl_webresource_client.utils import utils
    except ImportError as exc:
        raise ImportError(
            "Install chembl_webresource_client to use ChEMBL Beaker"
        ) from exc

    try:
        ctab = utils.smiles2ctab(smiles.strip())
        raw = utils.chemblDescriptors(ctab) if descriptor_set == "chembl" else utils.descriptors(ctab)
        payload = json.loads(raw) if isinstance(raw, str) else raw
    except Exception as exc:
        raise ReadAcrossAPIError(f"ChEMBL Beaker descriptor request failed: {exc}") from exc

    if isinstance(payload, list) and len(payload) == 1 and isinstance(payload[0], dict):
        return payload[0]
    if isinstance(payload, dict):
        return payload
    if payload == []:
        return {}
    raise ValueError("Unexpected ChEMBL Beaker descriptor response")


def _ctx_headers(api_key: Optional[str]) -> dict[str, str]:
    key = (api_key or os.getenv("CTX_API_KEY", "")).strip()
    if not key:
        raise ValueError(
            "EPA CTX requires a free API key. Request one from ccte_api@epa.gov "
            "and pass api_key=... or set CTX_API_KEY."
        )
    return {"x-api-key": key, "Accept": "application/json"}


def _ctx_batch(
    endpoint: str,
    dtxsids: str | Sequence[str],
    *,
    api_key: Optional[str],
    params: Optional[dict[str, Any]] = None,
    chunk_size: int = 200,
    timeout: float = 60.0,
    max_retries: int = 2,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    values = _as_list(dtxsids, "dtxsids")
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    headers = _ctx_headers(api_key)
    out: list[dict[str, Any]] = []
    for start in range(0, len(values), chunk_size):
        payload = _request_json(
            "POST", f"{_CTX_BASE}{endpoint}", provider="EPA CTX", params=params,
            json_body=values[start:start + chunk_size], headers=headers,
            timeout=timeout, max_retries=max_retries, session=session,
        )
        out.extend(_records(payload))
    return pd.json_normalize(out) if out else pd.DataFrame()


def ctx_chemical_details(
    dtxsids: str | Sequence[str],
    projection: str = "chemicaldetailstandard",
    api_key: Optional[str] = None,
    chunk_size: int = 200,
    timeout: float = 60.0,
    max_retries: int = 2,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    """Fetch CTX chemical details by DTXSID.

    Args:
        dtxsids: One DTXSID or a sequence.
        projection: CTX projection, e.g. ``chemicaldetailstandard`` or
            ``chemicalstructure``.
        api_key: Free EPA key or ``CTX_API_KEY`` environment variable.
        chunk_size: IDs per request; default 200 for conservative compatibility.
        timeout: Request timeout in seconds.
        max_retries: Retries for transient failures.
        session: Optional ``requests.Session``.

    Returns:
        DataFrame of CTX chemical records.

    Rate limits:
        CTX requires a free key from ccte_api@epa.gov. Batch limits are
        endpoint-specific; no universal requests/second quota is published.

    Example:
        ``ctx_chemical_details("DTXSID7020182", api_key="...")``
    """
    if not projection or not projection.strip():
        raise ValueError("projection must not be empty")
    return _ctx_batch(
        "/chemical/detail/search/by-dtxsid/", dtxsids, api_key=api_key,
        params={"projection": projection}, chunk_size=chunk_size, timeout=timeout,
        max_retries=max_retries, session=session,
    )


def ctx_properties(
    dtxsids: str | Sequence[str],
    kind: str = "experimental",
    api_key: Optional[str] = None,
    chunk_size: int = 200,
    timeout: float = 60.0,
    max_retries: int = 2,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    """Fetch CTX experimental or predicted physicochemical properties.

    Args:
        dtxsids: One DTXSID or a sequence.
        kind: ``"experimental"`` or ``"predicted"``.
        api_key: Free EPA key or ``CTX_API_KEY``.
        chunk_size: IDs per request. CTX documents up to 1000 for these property
            endpoints; the wrapper defaults to 200 conservatively.
        timeout: Request timeout in seconds.
        max_retries: Retries for transient failures.
        session: Optional ``requests.Session``.

    Returns:
        DataFrame of property records.

    Rate limits:
        Requires a free key from ccte_api@epa.gov; endpoint batch limits apply.

    Example:
        ``ctx_properties(["DTXSID7020182"], kind="predicted")``
    """
    if kind not in {"experimental", "predicted"}:
        raise ValueError("kind must be 'experimental' or 'predicted'")
    return _ctx_batch(
        f"/chemical/property/{kind}/search/by-dtxsid/", dtxsids,
        api_key=api_key, chunk_size=chunk_size, timeout=timeout,
        max_retries=max_retries, session=session,
    )


def ctx_bioactivity(
    dtxsids: str | Sequence[str],
    api_key: Optional[str] = None,
    chunk_size: int = 200,
    timeout: float = 60.0,
    max_retries: int = 2,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    """Fetch ToxCast/invitrodb records from the CTX Bioactivity API.

    Args:
        dtxsids: One DTXSID or a sequence.
        api_key: Free EPA key or ``CTX_API_KEY``.
        chunk_size: IDs per batch request.
        timeout: Request timeout in seconds.
        max_retries: Retries for transient failures.
        session: Optional ``requests.Session``.

    Returns:
        DataFrame of bioactivity records.

    Rate limits:
        Requires a free key from ccte_api@epa.gov; use batch calls conservatively.

    Example:
        ``ctx_bioactivity("DTXSID9020112", api_key="...")``
    """
    return _ctx_batch(
        "/bioactivity/data/search/by-dtxsid/", dtxsids, api_key=api_key,
        chunk_size=chunk_size, timeout=timeout, max_retries=max_retries,
        session=session,
    )


def ctx_hazard(
    dtxsids: str | Sequence[str],
    api_key: Optional[str] = None,
    chunk_size: int = 200,
    timeout: float = 60.0,
    max_retries: int = 2,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    """Fetch ToxVal records from the CTX Hazard API.

    Args:
        dtxsids: One DTXSID or a sequence.
        api_key: Free EPA key or ``CTX_API_KEY``.
        chunk_size: IDs per batch request.
        timeout: Request timeout in seconds.
        max_retries: Retries for transient failures.
        session: Optional ``requests.Session``.

    Returns:
        DataFrame of ToxVal hazard records.

    Rate limits:
        Requires a free key from ccte_api@epa.gov; use batch calls conservatively.

    Example:
        ``ctx_hazard("DTXSID7020182", api_key="...")``
    """
    return _ctx_batch(
        "/hazard/toxval/search/by-dtxsid/", dtxsids, api_key=api_key,
        chunk_size=chunk_size, timeout=timeout, max_retries=max_retries,
        session=session,
    )


def ctx_rank_analogues(
    query_smiles: str,
    candidate_dtxsids: Sequence[str],
    api_key: Optional[str] = None,
    top_n: int = 20,
    radius: int = 2,
    n_bits: int = 2048,
    timeout: float = 60.0,
    max_retries: int = 2,
    session: Optional[requests.Session] = None,
) -> pd.DataFrame:
    """Rank supplied CTX candidates by local Morgan/Tanimoto similarity.

    This is a transparent GenRA-style structural analogue ranking step, not an
    implementation of EPA GenRA predictions. CTX supplies candidate structures;
    RDKit performs similarity locally.

    Args:
        query_smiles: Target SMILES.
        candidate_dtxsids: Candidate DTXSIDs to rank.
        api_key: Free EPA key or ``CTX_API_KEY``.
        top_n: Maximum analogues returned.
        radius: Morgan radius.
        n_bits: Morgan fingerprint bit length.
        timeout: CTX structure-request timeout.
        max_retries: Retries for transient CTX failures.
        session: Optional ``requests.Session``.

    Returns:
        CTX structure records plus ``tanimoto_similarity``, descending.

    Rate limits:
        Only CTX structure retrieval consumes API calls; similarity is local.

    Example:
        ``ctx_rank_analogues("CCO", ["DTXSID7020182"], api_key="...")``
    """
    if not query_smiles or not query_smiles.strip():
        raise ValueError("query_smiles must not be empty")
    candidate_dtxsids = _as_list(candidate_dtxsids, "candidate_dtxsids")
    if top_n <= 0 or radius <= 0 or n_bits <= 0:
        raise ValueError("top_n, radius and n_bits must be positive")

    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator

    query_mol = Chem.MolFromSmiles(query_smiles)
    if query_mol is None:
        raise ValueError("query_smiles is not a valid SMILES")

    candidates = ctx_chemical_details(
        candidate_dtxsids, projection="chemicalstructure", api_key=api_key,
        timeout=timeout, max_retries=max_retries, session=session,
    )
    if candidates.empty:
        return candidates.assign(tanimoto_similarity=pd.Series(dtype=float))

    smiles_col = next(
        (name for name in ("smiles", "qsarReadySmiles", "SMILES", "canonicalSmiles")
         if name in candidates.columns),
        None,
    )
    if smiles_col is None:
        raise ReadAcrossAPIError(
            "CTX chemicalstructure response has no recognized SMILES column"
        )

    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    query_fp = generator.GetFingerprint(query_mol)
    similarities: list[float | None] = []
    for value in candidates[smiles_col]:
        mol = Chem.MolFromSmiles(str(value)) if pd.notna(value) else None
        if mol is None:
            similarities.append(None)
        else:
            similarities.append(float(DataStructs.TanimotoSimilarity(
                query_fp, generator.GetFingerprint(mol)
            )))

    out = candidates.copy()
    out["tanimoto_similarity"] = similarities
    out = out.dropna(subset=["tanimoto_similarity"])
    return out.sort_values("tanimoto_similarity", ascending=False).head(top_n).reset_index(drop=True)


def qsar_toolbox_request(
    endpoint: str,
    *,
    base_url: Optional[str] = None,
    method: str = "GET",
    params: Optional[dict[str, Any]] = None,
    json_body: Any = None,
    timeout: float = 60.0,
    max_retries: int = 1,
    session: Optional[requests.Session] = None,
) -> Any:
    """Call a locally running OECD QSAR Toolbox WebAPI endpoint.

    Software/setup:
        Install OECD QSAR Toolbox from https://qsartoolbox.org/. Start ``QSAR
        Toolbox WebSuite`` and note the printed WebAPI port, or run
        ``LMC.Toolbox.WebAPI.exe`` from ``Toolbox Server\\Bin``. Use a base URL
        such as ``http://127.0.0.1:51946/api/v6`` or set
        ``QSAR_TOOLBOX_API_URL``.

    Args:
        endpoint: Version-relative endpoint, e.g. ``/about/toolbox/version``.
        base_url: WebAPI root or ``QSAR_TOOLBOX_API_URL`` environment variable.
        method: HTTP method.
        params: Optional query parameters.
        json_body: Optional JSON request body.
        timeout: Request timeout. Profiling/data calls can require long values.
        max_retries: Retries for transient failures.
        session: Optional ``requests.Session``.

    Returns:
        Parsed JSON when possible, otherwise response text.

    Rate limits:
        Self-hosted local service; throughput depends on the Toolbox instance.

    Example:
        ``qsar_toolbox_request('/about/toolbox/version', base_url='http://127.0.0.1:51946/api/v6')``
    """
    root = (base_url or os.getenv("QSAR_TOOLBOX_API_URL", "")).strip()
    if not root:
        raise ValueError(
            "Set base_url or QSAR_TOOLBOX_API_URL, e.g. "
            "http://127.0.0.1:51946/api/v6"
        )
    if not endpoint or not endpoint.strip():
        raise ValueError("endpoint must not be empty")
    if timeout <= 0 or max_retries < 0:
        raise ValueError("timeout must be positive and max_retries must be >= 0")

    url = f"{root.rstrip('/')}/{endpoint.lstrip('/')}"
    client = session if session is not None else requests
    for attempt in range(max_retries + 1):
        try:
            response = client.request(
                method.upper(), url, params=params, json=json_body,
                headers={"Accept": "application/json, text/plain"}, timeout=timeout,
            )
        except requests.Timeout as exc:
            if attempt < max_retries:
                time.sleep(min(2**attempt, 8))
                continue
            raise ReadAcrossAPIError(
                f"OECD QSAR Toolbox request timed out after {timeout:g} s: {url}"
            ) from exc
        except requests.RequestException as exc:
            raise ReadAcrossAPIError(
                "Could not connect to OECD QSAR Toolbox WebAPI; verify that "
                f"WebSuite/WebAPI is running: {exc}"
            ) from exc

        if response.status_code in {429, 502, 503, 504} and attempt < max_retries:
            time.sleep(min(2**attempt, 8))
            continue
        if not response.ok:
            detail = response.text.strip().replace("\n", " ")[:300]
            raise ReadAcrossAPIError(
                f"OECD QSAR Toolbox returned HTTP {response.status_code}: {detail}"
            )
        try:
            return response.json()
        except ValueError:
            return response.text

    raise ReadAcrossAPIError("OECD QSAR Toolbox request failed after retries")


class WeightedTanimotoReadAcross(RegressorMixin, BaseEstimator):
    """Quantitative read-across regressor using Morgan/Tanimoto analogues.

    The estimator deliberately stays small: analogue selection, similarity
    weighting, structural-domain abstention and analogue-level traceability.
    Prediction intervals can be added with pharmatoxai.uncertainty without
    introducing another uncertainty implementation here.
    """

    def __init__(
        self,
        n_neighbors: int = 5,
        radius: int = 2,
        n_bits: int = 2048,
        min_similarity: float = 0.60,
        similarity_power: float = 2.0,
        min_effective_neighbors: float = 1.0,
    ):
        self.n_neighbors = n_neighbors
        self.radius = radius
        self.n_bits = n_bits
        self.min_similarity = min_similarity
        self.similarity_power = similarity_power
        self.min_effective_neighbors = min_effective_neighbors

    def _validate_params(self) -> None:
        if self.n_neighbors <= 0:
            raise ValueError("n_neighbors must be positive")
        if self.radius <= 0 or self.n_bits <= 0:
            raise ValueError("radius and n_bits must be positive")
        if not 0.0 <= self.min_similarity <= 1.0:
            raise ValueError("min_similarity must be between 0 and 1")
        if self.similarity_power < 0:
            raise ValueError("similarity_power must be >= 0")
        if self.min_effective_neighbors <= 0:
            raise ValueError("min_effective_neighbors must be positive")

    def _fingerprint(self, smiles: str):
        from rdkit import Chem
        from rdkit.Chem import rdFingerprintGenerator

        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            raise ValueError(f"Invalid SMILES: {smiles}")
        generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=self.radius,
            fpSize=self.n_bits,
        )
        return generator.GetFingerprint(mol)

    @staticmethod
    def _smiles_array(X) -> np.ndarray:
        values = np.asarray(X, dtype=object)
        if values.ndim == 2 and values.shape[1] == 1:
            values = values[:, 0]
        values = values.reshape(-1)
        if len(values) == 0:
            raise ValueError("X must not be empty")
        return values

    def fit(self, X, y):
        self._validate_params()
        smiles = self._smiles_array(X)
        values = np.asarray(y, dtype=float).reshape(-1)
        if len(smiles) != len(values):
            raise ValueError("X and y must have the same length")
        if not np.all(np.isfinite(values)):
            raise ValueError("y contains NaN or infinite values")

        self.smiles_ = smiles
        self.y_ = values
        self.fps_ = [self._fingerprint(s) for s in smiles]
        self.n_features_in_ = 1
        return self

    def _rank(self, smiles: str, exclude_index: int | None = None):
        from rdkit import DataStructs

        if not hasattr(self, "fps_"):
            raise ValueError("Estimator is not fitted")

        query_fp = self._fingerprint(smiles)
        similarities = np.asarray(
            DataStructs.BulkTanimotoSimilarity(query_fp, self.fps_),
            dtype=float,
        )
        order = np.argsort(similarities)[::-1]
        if exclude_index is not None:
            order = order[order != exclude_index]
        order = order[similarities[order] >= self.min_similarity]
        order = order[: self.n_neighbors]
        if len(order) == 0:
            raise ValueError(
                "Target is outside the structural applicability domain: "
                "no analogue meets min_similarity"
            )

        sims = similarities[order]
        weights = np.power(sims, self.similarity_power)
        if not np.any(weights > 0):
            weights = np.ones_like(sims)
        weights = weights / weights.sum()
        effective_n = float(1.0 / np.sum(np.square(weights)))
        if effective_n < self.min_effective_neighbors:
            raise ValueError(
                "Target is outside the structural applicability domain: "
                "insufficient effective analogue support"
            )
        return order, sims, weights, effective_n

    def _predict_one(self, smiles: str, exclude_index: int | None = None) -> float:
        idx, _, weights, _ = self._rank(smiles, exclude_index=exclude_index)
        return float(np.dot(weights, self.y_[idx]))

    def predict(self, X) -> np.ndarray:
        smiles = self._smiles_array(X)
        return np.asarray([self._predict_one(s) for s in smiles], dtype=float)

    def leave_one_out_predict(self) -> np.ndarray:
        """Predict each training compound without using itself as an analogue."""
        if not hasattr(self, "smiles_"):
            raise ValueError("Estimator is not fitted")
        return np.asarray(
            [
                self._predict_one(smiles, exclude_index=i)
                for i, smiles in enumerate(self.smiles_)
            ],
            dtype=float,
        )

    def explain(self, smiles: str) -> pd.DataFrame:
        """Return analogue-level evidence for one target."""
        idx, sims, weights, effective_n = self._rank(smiles)
        prediction = float(np.dot(weights, self.y_[idx]))
        local_variance = float(
            np.sum(weights * np.square(self.y_[idx] - prediction))
        )

        out = pd.DataFrame(
            {
                "source_index": idx.astype(int),
                "source_smiles": self.smiles_[idx],
                "endpoint": self.y_[idx],
                "tanimoto_similarity": sims,
                "weight": weights,
                "contribution": weights * self.y_[idx],
            }
        )
        out.attrs.update(
            {
                "prediction": prediction,
                "max_similarity": float(sims.max()),
                "mean_similarity": float(sims.mean()),
                "effective_neighbors": effective_n,
                "local_dispersion": float(np.sqrt(local_variance)),
                "radius": int(self.radius),
                "n_bits": int(self.n_bits),
                "min_similarity": float(self.min_similarity),
            }
        )
        return out
