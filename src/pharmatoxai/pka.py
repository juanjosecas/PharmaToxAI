"""pKa prediction adapters and fixed-width molecular features.

The OPERA integration intentionally treats OPERA as an external executable.
This keeps its MATLAB Runtime and PaDEL/CDK installation out of the Python
environment used by PharmaToxAI.
"""

from __future__ import annotations

import re
import subprocess
import tempfile
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd


OPERA_PKA_COLUMNS = {
    "pka_acidic": ("pKa_a_pred", "pka_a_pred", "acidic_pka"),
    "pka_basic": ("pKa_b_pred", "pka_b_pred", "basic_pka"),
    "pka_in_ad": ("AD_pKa", "ad_pka", "pka_ad"),
    "pka_ad_index": ("AD_index_pKa", "ad_index_pka"),
    "pka_confidence_index": ("Conf_index_pKa", "conf_index_pka"),
}


def parse_opera_pka_output(
    output: str | Path | pd.DataFrame,
    molecule_ids: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Normalize OPERA pKa CSV output to stable PharmaToxAI column names.

    Parameters
    ----------
    output
        OPERA CSV filename or an already loaded DataFrame.
    molecule_ids
        Expected molecule identifiers, in input order. When provided, the
        returned rows are reordered and missing OPERA rows are retained as NaN.

    Returns
    -------
    pandas.DataFrame
        Columns ``molecule_id``, ``pka_acidic``, ``pka_basic``,
        ``pka_in_ad``, ``pka_ad_index`` and ``pka_confidence_index``.
    """
    raw = output.copy() if isinstance(output, pd.DataFrame) else pd.read_csv(output)
    if raw.empty:
        raise ValueError("OPERA produced an empty pKa output table.")

    id_column = _find_column(
        raw,
        ("Molecule ID", "Molecule_ID", "MoleculeID", "Name", "ID"),
        required=False,
    )
    if id_column is None:
        if molecule_ids is None or len(molecule_ids) != len(raw):
            raise ValueError(
                "The OPERA output has no molecule identifier column and cannot "
                "be aligned safely."
            )
        ids = pd.Series(list(molecule_ids), index=raw.index, dtype="string")
    else:
        ids = raw[id_column].astype("string")

    normalized = pd.DataFrame({"molecule_id": ids})
    for target, aliases in OPERA_PKA_COLUMNS.items():
        source = _find_column(
            raw,
            aliases,
            required=target in {"pka_acidic", "pka_basic"},
        )
        normalized[target] = (
            pd.to_numeric(raw[source], errors="coerce") if source is not None else np.nan
        )

    if molecule_ids is not None:
        expected = pd.DataFrame({"molecule_id": pd.Series(molecule_ids, dtype="string")})
        if normalized["molecule_id"].duplicated().any():
            duplicates = normalized.loc[
                normalized["molecule_id"].duplicated(), "molecule_id"
            ].tolist()
            raise ValueError(f"Duplicate molecule identifiers in OPERA output: {duplicates[:5]}")
        expected_ids = set(molecule_ids)
        unexpected = sorted(
            set(normalized["molecule_id"].dropna().tolist()) - expected_ids
        )
        if unexpected:
            raise ValueError(
                f"Unexpected molecule identifiers in OPERA output: {unexpected[:5]}"
            )
        normalized = expected.merge(
            normalized,
            on="molecule_id",
            how="left",
            validate="one_to_one",
        )

    normalized["pka_in_ad"] = normalized["pka_in_ad"].map(_coerce_ad_value)
    return normalized.reset_index(drop=True)


def predict_pka_opera(
    data: pd.DataFrame,
    opera_executable: str | Path,
    smiles_col: str = "SMILES",
    mcr_directory: str | Path | None = None,
    standardize: bool = True,
    timeout: float = 1800.0,
    extra_args: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Predict strongest acidic/basic pKa values with a local OPERA install.

    Invalid SMILES are retained with NaN predictions and ``invalid_smiles`` in
    ``pka_status``. OPERA's applicability-domain and confidence outputs are
    preserved. OPERA 2.9 is the tested command-line contract.

    Parameters
    ----------
    data
        Input table containing a SMILES column.
    opera_executable
        OPERA command-line launcher or executable.
    smiles_col
        Name of the SMILES column.
    mcr_directory
        MATLAB Runtime directory required by ``run_OPERA.sh`` installations.
    standardize
        Ask OPERA to generate its QSAR-ready structure before prediction.
    timeout
        Maximum subprocess runtime in seconds.
    extra_args
        Additional OPERA CLI arguments.

    Returns
    -------
    pandas.DataFrame
        pKa predictions aligned to the original input index.
    """
    if smiles_col not in data.columns:
        raise KeyError(f"SMILES column not found: {smiles_col}")
    executable = Path(opera_executable).expanduser().resolve()
    if not executable.is_file():
        raise FileNotFoundError(f"OPERA executable not found: {executable}")
    if timeout <= 0:
        raise ValueError("timeout must be greater than zero.")

    from rdkit import Chem

    result = pd.DataFrame(index=data.index)
    for column in OPERA_PKA_COLUMNS:
        if column == "pka_in_ad":
            continue
        result[column] = np.nan
    result["pka_in_ad"] = pd.Series(pd.NA, index=data.index, dtype="boolean")
    result["pka_status"] = "invalid_smiles"

    valid_rows: list[tuple[object, str, object]] = []
    for position, (index, value) in enumerate(data[smiles_col].items()):
        mol = Chem.MolFromSmiles(str(value)) if pd.notna(value) else None
        if mol is not None:
            valid_rows.append((index, f"PTXAI_{position:08d}", mol))

    if not valid_rows:
        return result

    with tempfile.TemporaryDirectory(prefix="pharmatoxai_opera_") as temp_directory:
        temp_path = Path(temp_directory)
        input_path = temp_path / "molecules.sdf"
        output_path = temp_path / "pka_predictions.csv"
        writer = Chem.SDWriter(str(input_path))
        try:
            for _, molecule_id, mol in valid_rows:
                mol.SetProp("_Name", molecule_id)
                writer.write(mol)
        finally:
            writer.close()

        command = _build_opera_command(
            executable=executable,
            input_path=input_path,
            output_path=output_path,
            mcr_directory=mcr_directory,
            standardize=standardize,
            extra_args=extra_args,
        )
        completed = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        if completed.returncode != 0:
            message = completed.stderr.strip() or completed.stdout.strip()
            raise RuntimeError(
                f"OPERA pKa prediction failed with exit code {completed.returncode}: "
                f"{message[-1000:]}"
            )
        if not output_path.is_file():
            raise RuntimeError("OPERA completed without creating the requested CSV output.")

        molecule_ids = [row[1] for row in valid_rows]
        predictions = parse_opera_pka_output(output_path, molecule_ids=molecule_ids)

    predictions.index = [row[0] for row in valid_rows]
    for column in OPERA_PKA_COLUMNS:
        result.loc[predictions.index, column] = predictions[column]
    predicted_mask = predictions[["pka_acidic", "pka_basic"]].notna().any(axis=1)
    result.loc[predictions.index, "pka_status"] = np.where(
        predicted_mask.to_numpy(), "predicted", "not_ionizable_or_failed"
    )
    return result


def pka_features_from_predictions(
    predictions: pd.DataFrame,
    ph_values: Iterable[float] = (2.0, 6.5, 7.4),
) -> pd.DataFrame:
    """Create fixed-width pKa and ionization features for QSAR/QSPR models.

    Parameters
    ----------
    predictions
        DataFrame containing ``pka_acidic`` and ``pka_basic`` columns (and
        optionally OPERA metadata such as ``pka_in_ad``).
    ph_values
        Iterable of pH values at which to compute ionized-fraction features.

    Returns
    -------
    pandas.DataFrame
        Copy of the input pKa columns (when present) plus fixed-width columns
        ``pka_acid_fraction_ionized_ph_*`` and ``pka_base_fraction_ionized_ph_*``.
        Missing pKa values remain missing in the derived features.
    """
    required = {"pka_acidic", "pka_basic"}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise KeyError(f"Missing pKa prediction columns: {missing}")

    base_columns = [
        column for column in OPERA_PKA_COLUMNS if column in predictions.columns
    ]
    if "pka_status" in predictions.columns:
        base_columns.append("pka_status")

    features = predictions[base_columns].copy()
    acidic = pd.to_numeric(features["pka_acidic"], errors="coerce")
    basic = pd.to_numeric(features["pka_basic"], errors="coerce")

    seen_names: set[str] = set()
    for ph_value in ph_values:
        ph = float(ph_value)
        if not np.isfinite(ph):
            raise ValueError("All pH values must be finite numbers.")
        suffix = _ph_suffix(ph)
        if suffix in seen_names:
            raise ValueError(
                f"Duplicate pH feature name after normalization: {ph_value}"
            )
        seen_names.add(suffix)
        features[f"pka_acid_fraction_ionized_ph_{suffix}"] = _stable_fraction(
            ph - acidic
        )
        features[f"pka_base_fraction_ionized_ph_{suffix}"] = _stable_fraction(
            basic - ph
        )

    return features


def add_opera_pka_features(
    data: pd.DataFrame,
    opera_executable: str | Path,
    smiles_col: str = "SMILES",
    ph_values: Iterable[float] = (2.0, 6.5, 7.4),
    mcr_directory: str | Path | None = None,
    standardize: bool = True,
    timeout: float = 1800.0,
    extra_args: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Append OPERA pKa outputs and ionization features to a copy of a table."""
    predictions = predict_pka_opera(
        data=data,
        opera_executable=opera_executable,
        smiles_col=smiles_col,
        mcr_directory=mcr_directory,
        standardize=standardize,
        timeout=timeout,
        extra_args=extra_args,
    )
    features = pka_features_from_predictions(predictions, ph_values=ph_values)
    collisions = sorted(set(data.columns) & set(features.columns))
    if collisions:
        raise ValueError(f"pKa feature name collision: {collisions}")
    return data.copy().join(features)


def _find_column(
    data: pd.DataFrame,
    aliases: Sequence[str],
    required: bool,
) -> str | None:
    normalized = {_normalize_column_name(column): column for column in data.columns}
    for alias in aliases:
        match = normalized.get(_normalize_column_name(alias))
        if match is not None:
            return match
    if required:
        raise ValueError(
            f"OPERA output is missing a required column. Expected one of: {list(aliases)}"
        )
    return None


def _normalize_column_name(value: object) -> str:
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def _coerce_ad_value(value: object) -> object:
    if pd.isna(value):
        return pd.NA
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"1", "true", "yes", "in", "inside"}:
            return True
        if normalized in {"0", "false", "no", "out", "outside"}:
            return False

    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return pd.NA
    if numeric in {0, 1}:
        return bool(int(numeric))

    raise ValueError(f"Unexpected applicability-domain flag value: {value!r}")


def _build_opera_command(
    executable: Path,
    input_path: Path,
    output_path: Path,
    mcr_directory: str | Path | None,
    standardize: bool,
    extra_args: Sequence[str] | None,
) -> list[str]:
    command = [str(executable)]
    if mcr_directory is not None:
        mcr_path = Path(mcr_directory).expanduser().resolve()
        if not mcr_path.is_dir():
            raise FileNotFoundError(f"MATLAB Runtime directory not found: {mcr_path}")
        command.append(str(mcr_path))
    command.extend(
        [
            "-s",
            str(input_path),
            "-o",
            str(output_path),
            "-e",
            "pKa",
            "-v",
            "0",
            "-c",
        ]
    )
    if standardize:
        command.append("-st")
    if extra_args:
        command.extend(str(argument) for argument in extra_args)
    return command


def _stable_fraction(log10_ratio: pd.Series) -> pd.Series:
    clipped = np.clip(pd.to_numeric(log10_ratio, errors="coerce"), -300.0, 300.0)
    return 1.0 / (1.0 + np.power(10.0, -clipped))


def _ph_suffix(ph: float) -> str:
    return format(ph, "g").replace("-", "neg_").replace(".", "_")
