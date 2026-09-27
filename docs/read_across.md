# Read-across and remote similarity APIs

`pharmatoxai.read_across` adds optional remote similarity/read-across helpers without changing the core QSAR/ADMET pipeline. The module uses dependencies already present in PharmaToxAI (`requests`, `pandas`, RDKit and `chembl_webresource_client`). No additional package is required.

## PubChem

PharmaToxAI already contains generic PubChem property and identifier helpers in `pharmatoxai.database_download`. The new module therefore adds only the missing server-side 2D similarity search.

```python
from pharmatoxai.database_download import fetch_pubchem_compound_properties
from pharmatoxai.read_across import pubchem_similarity_search

similar = pubchem_similarity_search(
    "CC(=O)Oc1ccccc1C(=O)O",
    namespace="smiles",
    threshold=90,
    max_records=50,
)

properties = fetch_pubchem_compound_properties(
    [2244, 3672],
    namespace="cid",
)
```

`pubchem_similarity_search(..., properties=[...])` can request properties in the same similarity call. PubChem applies the Tanimoto threshold server-side but this endpoint does not return an individual Tanimoto score for each result.

PUG REST should be used conservatively (roughly no more than 5 requests/s). HTTP 429/502/503/504 and timeouts are retried with short backoff. PubChem does not provide a PUG REST API key for bypassing usage limits.

## ChEMBL and Beaker

```python
from pharmatoxai.read_across import (
    chembl_beaker_descriptors,
    chembl_molecule_activities,
    chembl_similarity_search,
)

analogues = chembl_similarity_search(
    "CHEMBL25",
    threshold=80,
    max_records=100,
)

activities = chembl_molecule_activities("CHEMBL25", max_records=500)

chembl_desc = chembl_beaker_descriptors(
    "CC(=O)Oc1ccccc1C(=O)O",
    descriptor_set="chembl",
)

rdkit_desc = chembl_beaker_descriptors(
    "CC(=O)Oc1ccccc1C(=O)O",
    descriptor_set="rdkit",
)
```

The similarity endpoint accepts SMILES, ChEMBL molecule IDs and InChIKeys. `descriptor_set="chembl"` calls the selected descriptor set exposed by ChEMBL Beaker; `descriptor_set="rdkit"` requests the complete RDKit descriptor set exposed by Beaker.

ChEMBL does not currently publish a single fixed high-throughput request quota for these endpoints. Avoid tight loops and respect `429 Retry-After` responses.

## EPA CTX / CompTox

CTX requires a free individual API key. Request it from `ccte_api@epa.gov`. Pass it explicitly or set:

```bash
export CTX_API_KEY="your-key"
```

```python
from pharmatoxai.read_across import (
    ctx_bioactivity,
    ctx_chemical_details,
    ctx_hazard,
    ctx_properties,
    ctx_rank_analogues,
)

ids = ["DTXSID7020182", "DTXSID9020112"]

chemicals = ctx_chemical_details(ids)
experimental = ctx_properties(ids, kind="experimental")
predicted = ctx_properties(ids, kind="predicted")
bioactivity = ctx_bioactivity(ids)
hazard = ctx_hazard(ids)
```

The wrappers use the current CTX base URL:

```text
https://comptox.epa.gov/ctx-api
```

The older `https://api-ccte.epa.gov/` service was decommissioned in 2025.

### GenRA-style analogue ranking

The current public CTX Chemical API exposes SMILES-based chemical detail lookup, but the public implementation resolves the SMILES to an InChIKey and performs an identity lookup rather than returning a server-side Tanimoto neighbourhood. `ctx_rank_analogues` therefore does not claim to implement EPA GenRA.

Instead, it retrieves CTX structures for a supplied candidate pool and performs transparent Morgan/Tanimoto ranking locally with RDKit:

```python
analogues = ctx_rank_analogues(
    query_smiles="CC(=O)Oc1ccccc1C(=O)O",
    candidate_dtxsids=[
        "DTXSID7020182",
        "DTXSID9020112",
    ],
    top_n=20,
)
```

This is useful as the structural-neighbour step of a read-across workflow. It is not a replacement for EPA GenRA's full analogue selection, biological similarity, data-gap filling or prediction workflow.

CTX batch limits vary by endpoint. The wrappers default to conservative chunks of 200 DTXSIDs. Property endpoints document maxima up to 1000 DTXSIDs, but the lower default avoids relying on endpoint-specific limits. A universal requests/second quota is not currently published.

## OECD QSAR Toolbox WebAPI (optional, local)

No additional Python dependency is added. The wrapper talks directly to a locally running Toolbox WebAPI.

1. Download and install OECD QSAR Toolbox from <https://qsartoolbox.org/>.
2. Start **QSAR Toolbox WebSuite** installed with Toolbox. It prints a message similar to `WebAPI running on port 51946`.
3. Alternatively, run `LMC.Toolbox.WebAPI.exe` from `Toolbox Server\Bin`, for example:

```text
LMC.Toolbox.WebAPI.exe --urls="http://127.0.0.1:51946"
```

4. Point PharmaToxAI to the versioned API root:

```bash
export QSAR_TOOLBOX_API_URL="http://127.0.0.1:51946/api/v6"
```

Then call any endpoint supported by the installed Toolbox version:

```python
from pharmatoxai.read_across import qsar_toolbox_request

version = qsar_toolbox_request("/about/toolbox/version")
calculators = qsar_toolbox_request("/calculation")
```

The generic wrapper is intentional: installed Toolbox modules and WebAPI versions can expose different profiler, metabolism, calculation and data-retrieval endpoints. Keeping the endpoint explicit avoids hard-coding a version-specific workflow into PharmaToxAI.

## Error handling

Remote wrappers raise `ReadAcrossAPIError` for HTTP, timeout and response-format failures. Invalid local arguments raise `ValueError`. CTX functions also raise `ValueError` when no API key is supplied.

```python
from pharmatoxai.read_across import ReadAcrossAPIError, pubchem_similarity_search

try:
    hits = pubchem_similarity_search("CCO", threshold=90)
except ReadAcrossAPIError as exc:
    print(exc)
```

## Limitations

- Structural similarity is representation- and fingerprint-dependent. A high Tanimoto value does not establish toxicological or pharmacological read-across validity.
- PubChem `fastsimilarity_2d` returns thresholded hits but not a per-hit similarity score in the response used here.
- ChEMBL activity records are heterogeneous in assay type, units, relation operators and curation level; they require endpoint-specific filtering before quantitative read-across.
- CTX coverage differs across chemistry, ToxCast bioactivity and ToxVal hazard domains. Missing data are expected and should not be interpreted as negative evidence.
- `ctx_rank_analogues` ranks a supplied candidate pool only. It is deliberately not labelled as EPA GenRA.
- OECD QSAR Toolbox is external Windows software. The local WebAPI must be installed and running separately; long profiling/data-retrieval workflows may require much longer timeouts than simple version calls.


## Quantitative read-across

For local quantitative read-across with a continuous endpoint, use
WeightedTanimotoReadAcross. It is deliberately implemented in the existing
read_across module and uses only dependencies already required by PharmaToxAI.

\`\`\`python
from pharmatoxai import WeightedTanimotoReadAcross

model = WeightedTanimotoReadAcross(
    n_neighbors=5,
    min_similarity=0.65,
    similarity_power=2.0,
    min_effective_neighbors=1.5,
)

model.fit(
    ["CCO", "CCCO", "CCCCO", "CCN"],
    [1.2, 1.8, 2.5, 1.5],
)

prediction = model.predict(["CCCO"])[0]
analogues = model.explain("CCCO")
print(prediction)
print(analogues)
print(analogues.attrs)
\`\`\`

The prediction is a similarity-weighted mean of the selected source chemicals.
The explanation table stores each analogue, its endpoint value, Tanimoto
similarity, normalized weight and contribution. Metadata include the maximum and
mean similarity, effective number of analogues and local endpoint dispersion.

If no source chemical reaches min_similarity, or if the effective analogue
support is below min_effective_neighbors, the estimator abstains instead of
silently extrapolating.

For validation without self-neighbour leakage:

\`\`\`python
loo_prediction = model.leave_one_out_predict()
\`\`\`

Prediction intervals are intentionally not reimplemented here. The estimator
follows the scikit-learn fit/predict interface and can be passed to the existing
pharmatoxai.uncertainty conformal-calibration functions.
