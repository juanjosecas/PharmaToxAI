# Data and model provenance

The Apache-2.0 license for PharmaToxAI source code does not automatically
license datasets or trained-model artifacts.

The following tracked data and generated artifacts were removed from the
working tree pending a redistribution-rights assessment:

- `models/lgbm_logPapp_caco2/`: metadata attributed the data to Acuña-Guzman
  et al. (2024), https://doi.org/10.3390/ph17060750.
- `models/lgbm_pIC50_ROS_DPPH_30mins/`: metadata identified
  `AODB_DPPH_30_minutes_incubation` as its dataset origin.
- `notebooks/ChemBL/*.csv`: derived chemical activity tables whose upstream
  attribution and reuse conditions require documentation.

Before publishing any such artifact, record source URL/DOI, accession/version,
upstream license, rights holder, attribution, transformation methods and the
scope of authorized redistribution. Preserve model training provenance.

These files may still exist in older Git commits or other branch/tag histories.
Deletion from the current branch is not a history purge.
