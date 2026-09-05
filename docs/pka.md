# pKa prediction and pKa-derived features

PharmaToxAI can use the pretrained pKa models distributed with OPERA 2.9. The
integration is an adapter: OPERA remains a separate local installation and
PharmaToxAI sends structures to its command-line interface. This avoids adding
the MATLAB Runtime, PaDEL and CDK to the Python environment.

OPERA reports the strongest acidic and strongest basic pKa, whether the
prediction is inside its applicability domain, an applicability-domain index
and a confidence index. PharmaToxAI preserves those outputs and can add
Henderson-Hasselbalch ionized-fraction features at selected pH values.

## Requirements

- Python 3.11 or newer, as required by PharmaToxAI.
- A local OPERA 2.9 command-line installation for Linux or Windows.
- RDKit from the normal PharmaToxAI environment.

OPERA is not installed by `pip install pharmatoxai`. Download the appropriate
command-line release from <https://github.com/NIEHS/OPERA/releases> and follow
its installer instructions.

## Usage

```python
from pharmatoxai.pka import add_opera_pka_features

featured = add_opera_pka_features(
    data=df,
    smiles_col="SMILES",
    opera_executable="/opt/OPERA/run_OPERA.sh",
    mcr_directory="/opt/OPERA/runtime/v912",
    ph_values=(1.5, 6.8, 7.4),
)
```

The returned table includes:

- `pka_acidic` and `pka_basic`;
- `pka_in_ad`, `pka_ad_index` and `pka_confidence_index`;
- `pka_status` (one of `predicted`, `invalid_smiles`, `not_ionizable_or_failed`);
- `pka_acid_fraction_ionized_ph_*`;
- `pka_base_fraction_ionized_ph_*`.

The table can be passed through the existing feature-cleaning, splitting,
training, model-bundle and inference functions. Persist the selected pKa
columns in the model's feature names exactly as for any other descriptor.

## Scientific scope

The pH-derived columns apply Henderson-Hasselbalch independently to OPERA's
strongest acidic and basic sites. They are useful fixed-width QSAR features,
but they are not microscopic pKa values or a thermodynamic microstate
population model. For polyprotic compounds, tautomer-coupled ionization or
detailed protonation-state generation, use a site-aware model and retain its
microstate representation instead of interpreting these fractions as exact
species populations.

OPERA standardization is enabled by default. Invalid input SMILES are retained
with missing pKa values. A missing acidic or basic prediction may mean that
OPERA classified the molecule as lacking that ionization type; it must not be
imputed as pKa zero.

## Training a project-specific pKa model

The existing PharmaToxAI regression workflow can train separate models for
acidic and basic pKa. Separate the endpoints before splitting, calculate the
same descriptors for train and inference, use a scaffold split, calibrate an
applicability domain and save each experiment as a model bundle. A numeric pKa
regressor alone does not identify ionizable sites or decide whether the acidic
or basic model applies. That requires a preceding ionization classifier or
explicit site annotations; OPERA already contains this decision stage.

## References

- Mansouri et al. (2019), *Open-source QSAR models for pKa prediction using
  multiple machine learning approaches*, Journal of Cheminformatics,
  <https://doi.org/10.1186/s13321-019-0384-1>.
- OPERA source and releases: <https://github.com/NIEHS/OPERA>.
- Pan et al. (2021), *MolGpKa: A Web Server for Small Molecule pKa Prediction
  Using a Graph-Convolutional Neural Network*, Journal of Chemical Information
  and Modeling, <https://doi.org/10.1021/acs.jcim.1c00075>.
