"""Activity-cliff detection and characterization utilities."""

from __future__ import annotations

from collections import defaultdict
from itertools import combinations
from typing import Any, Iterable

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator, rdMMPA
from rdkit.Chem.Scaffolds import MurckoScaffold


_UNIT_TO_MOLAR = {
    "m": 1.0,
    "mm": 1e-3,
    "um": 1e-6,
    "µm": 1e-6,
    "μm": 1e-6,
    "nm": 1e-9,
    "pm": 1e-12,
}
_QUALIFIERS = {"=", "<", "<=", ">", ">="}
_PAIR_COLUMNS = [
    "context_id",
    "compound_id_1",
    "compound_id_2",
    "canonical_isomeric_smiles_1",
    "canonical_isomeric_smiles_2",
    "pactivity_1",
    "pactivity_2",
    "pactivity_lower_1",
    "pactivity_upper_1",
    "pactivity_lower_2",
    "pactivity_upper_2",
    "similarity",
    "passes_similarity_threshold",
    "is_mmp",
    "mmp_core",
    "mmp_core_heavy_atoms",
    "variable_fragment_1",
    "variable_fragment_2",
    "variable_heavy_atoms_1",
    "variable_heavy_atoms_2",
    "mmp_transformation",
]
_PAIR_RESULT_COLUMNS = _PAIR_COLUMNS + [
    "delta_pactivity",
    "delta_pactivity_lower",
    "delta_pactivity_upper",
    "pair_class",
    "is_cliff",
    "cliff_by_mmp",
    "cliff_by_similarity",
    "cliff_consensus",
    "potency_direction",
    "more_active_compound_id",
    "activity_fold_change",
    "sali",
    "regularized_sali",
    "fingerprint_collision_or_stereoisomer",
    "sas_region",
    "structural_cliff_class",
    "structural_class_confidence",
    "structural_class_reason",
]


def _validate_columns(df: pd.DataFrame, columns: Iterable[str | None]) -> None:
    missing = [column for column in columns if column is not None and column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def _normalize_unit(unit: Any) -> str | None:
    if pd.isna(unit):
        return None
    text = str(unit).strip().replace("μ", "µ").lower()
    aliases = {
        "molar": "m",
        "mol/l": "m",
        "millimolar": "mm",
        "mmol/l": "mm",
        "micromolar": "µm",
        "umol/l": "um",
        "µmol/l": "µm",
        "nanomolar": "nm",
        "nmol/l": "nm",
        "picomolar": "pm",
        "pmol/l": "pm",
    }
    return aliases.get(text, text)


def _activity_interval(value: Any, unit: Any, scale: str, qualifier: Any) -> tuple[float, float, float]:
    numeric_value = float(value)
    if not np.isfinite(numeric_value):
        raise ValueError("activity_not_finite")

    normalized_scale = str(scale).strip().lower()
    normalized_qualifier = "=" if qualifier is None or pd.isna(qualifier) else str(qualifier).strip()
    if normalized_qualifier not in _QUALIFIERS:
        raise ValueError("unsupported_activity_qualifier")

    if normalized_scale in {"pactivity", "pic50", "pki", "pec50"}:
        point = numeric_value
        direct_qualifier = normalized_qualifier
    elif normalized_scale in {"concentration", "molar", "activity"}:
        normalized_unit = _normalize_unit(unit)
        if normalized_unit not in _UNIT_TO_MOLAR:
            raise ValueError("unsupported_activity_unit")
        if numeric_value <= 0:
            raise ValueError("nonpositive_concentration")
        point = float(-np.log10(numeric_value * _UNIT_TO_MOLAR[normalized_unit]))
        direct_qualifier = {
            "=": "=",
            "<": ">",
            "<=": ">=",
            ">": "<",
            ">=": "<=",
        }[normalized_qualifier]
    else:
        raise ValueError("unsupported_activity_scale")

    lower = point if direct_qualifier in {"=", ">", ">="} else -np.inf
    upper = point if direct_qualifier in {"=", "<", "<="} else np.inf
    exact = point if direct_qualifier == "=" else np.nan
    return exact, lower, upper


def prepare_activity_data(
    df: pd.DataFrame,
    smiles_col: str,
    compound_id_col: str,
    activity_col: str,
    activity_unit_col: str | None = None,
    activity_type_col: str | None = None,
    activity_qualifier_col: str | None = None,
    context_cols: list[str] | None = None,
    activity_scale: str = "concentration",
    invalid_smiles_policy: str = "reject",
    invalid_activity_policy: str = "reject",
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, str]]]:
    """Validate structures and convert activities to explicit pActivity intervals.

    Args:
        df: Input table with structures, identifiers, and activities.
        smiles_col: Column containing SMILES.
        compound_id_col: Stable compound identifier column.
        activity_col: Numeric activity column.
        activity_unit_col: Optional concentration-unit column.
        activity_type_col: Optional activity type included in context matching.
        activity_qualifier_col: Optional qualifier column containing =, <, <=, >, or >=.
        context_cols: Experimental columns that define comparable groups.
        activity_scale: Either concentration-like input or an existing pActivity scale.
        invalid_smiles_policy: ``reject`` or ``error`` for invalid structures.
        invalid_activity_policy: ``reject`` or ``error`` for invalid activities.

    Returns:
        Tuple of valid rows, rejected rows, and structured metadata warnings.
    """
    context_cols = list(context_cols or [])
    if activity_type_col and activity_type_col not in context_cols:
        context_cols.append(activity_type_col)
    _validate_columns(
        df,
        [smiles_col, compound_id_col, activity_col, activity_unit_col, activity_qualifier_col, *context_cols],
    )
    if invalid_smiles_policy not in {"reject", "error"}:
        raise ValueError("invalid_smiles_policy must be 'reject' or 'error'.")
    if invalid_activity_policy not in {"reject", "error"}:
        raise ValueError("invalid_activity_policy must be 'reject' or 'error'.")

    work = df.copy()
    work["source_index"] = df.index
    valid_records: list[dict[str, Any]] = []
    rejected_records: list[dict[str, Any]] = []

    for _, row in work.iterrows():
        record = row.to_dict()
        if context_cols:
            record["context_id"] = "|".join(
                "<NA>" if pd.isna(record.get(column)) else str(record.get(column))
                for column in context_cols
            )
        else:
            record["context_id"] = "__all__"
        smiles = record.get(smiles_col)
        mol = Chem.MolFromSmiles(str(smiles)) if not pd.isna(smiles) else None
        if mol is None:
            if invalid_smiles_policy == "error":
                raise ValueError(f"Invalid SMILES at source index {record['source_index']!r}: {smiles!r}")
            record["rejection_reason"] = "invalid_smiles"
            rejected_records.append(record)
            continue

        try:
            exact, lower, upper = _activity_interval(
                record.get(activity_col),
                record.get(activity_unit_col) if activity_unit_col else None,
                activity_scale,
                record.get(activity_qualifier_col) if activity_qualifier_col else "=",
            )
        except (TypeError, ValueError) as exc:
            reason = str(exc)
            if invalid_activity_policy == "error":
                raise ValueError(
                    f"Invalid activity at source index {record['source_index']!r}: {reason}"
                ) from exc
            record["rejection_reason"] = reason
            rejected_records.append(record)
            continue

        canonical_isomeric = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        connectivity_mol = Chem.Mol(mol)
        Chem.RemoveStereochemistry(connectivity_mol)
        connectivity = Chem.MolToSmiles(connectivity_mol, canonical=True, isomericSmiles=False)
        scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol)

        record.update(
            {
                "original_smiles": str(smiles),
                "standardized_isomeric_smiles": canonical_isomeric,
                "canonical_isomeric_smiles": canonical_isomeric,
                "connectivity_smiles": connectivity,
                "scaffold_smiles": Chem.MolToSmiles(scaffold_mol, canonical=True, isomericSmiles=True),
                "pactivity": exact,
                "pactivity_lower": lower,
                "pactivity_upper": upper,
                "activity_is_censored": not np.isfinite(exact),
            }
        )
        valid_records.append(record)

    valid = pd.DataFrame(valid_records)
    rejected = pd.DataFrame(rejected_records)
    generated_columns = [
        "context_id",
        "source_index",
        "original_smiles",
        "standardized_isomeric_smiles",
        "canonical_isomeric_smiles",
        "connectivity_smiles",
        "scaffold_smiles",
        "pactivity",
        "pactivity_lower",
        "pactivity_upper",
        "activity_is_censored",
    ]
    if valid.empty:
        valid = pd.DataFrame(columns=list(work.columns) + generated_columns)
    if rejected.empty:
        rejected = pd.DataFrame(columns=list(work.columns) + ["context_id", "rejection_reason"])
    warnings: list[dict[str, str]] = []
    if not context_cols:
        warnings.append(
            {
                "code": "empty_context_cols",
                "message": "All valid rows were treated as one experimental context; comparability is the caller's responsibility.",
            }
        )
    return valid, rejected, warnings


def summarize_activity_replicates(
    prepared_df: pd.DataFrame,
    compound_id_col: str,
    replicate_policy: str = "median",
    replicate_conflict_threshold: float = 1.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Collapse exact structural replicates within context and report conflicts.

    Args:
        prepared_df: Output from :func:`prepare_activity_data`.
        compound_id_col: Compound identifier retained in the summary.
        replicate_policy: ``median``, ``error``, or ``reject_conflicts``.
        replicate_conflict_threshold: pActivity range above which replicates conflict.

    Returns:
        Tuple of one compound row per isomeric structure/context and conflict rows.
    """
    if replicate_policy not in {"median", "error", "reject_conflicts"}:
        raise ValueError("replicate_policy must be 'median', 'error', or 'reject_conflicts'.")
    if prepared_df.empty:
        return prepared_df.copy(), pd.DataFrame()

    group_cols = ["context_id", "canonical_isomeric_smiles"]
    compounds: list[dict[str, Any]] = []
    conflicts: list[dict[str, Any]] = []
    for _, group in prepared_df.groupby(group_cols, sort=True, dropna=False):
        exact_values = group["pactivity"].dropna().astype(float)
        lower_values = group["pactivity_lower"].astype(float)
        upper_values = group["pactivity_upper"].astype(float)
        finite_bounds = pd.concat(
            [lower_values[np.isfinite(lower_values)], upper_values[np.isfinite(upper_values)]],
            ignore_index=True,
        )
        activity_min = float(finite_bounds.min()) if not finite_bounds.empty else np.nan
        activity_max = float(finite_bounds.max()) if not finite_bounds.empty else np.nan
        activity_range = activity_max - activity_min if np.isfinite(activity_min + activity_max) else np.nan
        conflict = bool(np.isfinite(activity_range) and activity_range > replicate_conflict_threshold)
        first = group.sort_values("source_index", key=lambda values: values.astype(str)).iloc[0].to_dict()
        source_indices = tuple(group["source_index"].tolist())
        compound_ids = tuple(group[compound_id_col].astype(str).tolist())
        summary = dict(first)
        has_censored_replicate = bool(group["activity_is_censored"].astype(bool).any())
        summary.update(
            {
                "compound_id": str(first[compound_id_col]),
                "source_indices": source_indices,
                "replicate_compound_ids": compound_ids,
                "replicate_count": int(len(group)),
                "pactivity_median": float(exact_values.median()) if not exact_values.empty else np.nan,
                "pactivity_min": activity_min,
                "pactivity_max": activity_max,
                "pactivity_range": activity_range,
                "replicate_conflict": conflict,
                "pactivity": (
                    float(exact_values.median())
                    if not exact_values.empty and not has_censored_replicate
                    else np.nan
                ),
                "pactivity_lower": float(lower_values.median()),
                "pactivity_upper": float(upper_values.median()),
                "activity_is_censored": has_censored_replicate or exact_values.empty,
            }
        )
        if conflict:
            conflicts.append(summary)
            if replicate_policy == "error":
                raise ValueError(
                    f"Conflicting replicates for {first['canonical_isomeric_smiles']!r} in context {first['context_id']!r}."
                )
            if replicate_policy == "reject_conflicts":
                continue
        compounds.append(summary)
    return pd.DataFrame(compounds), pd.DataFrame(conflicts)


def _fingerprint(mol: Chem.Mol, fingerprint_type: str, radius: int, n_bits: int, use_chirality: bool):
    if fingerprint_type == "morgan":
        generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=radius,
            fpSize=n_bits,
            includeChirality=use_chirality,
        )
        return generator.GetFingerprint(mol)
    if fingerprint_type == "maccs":
        return MACCSkeys.GenMACCSKeys(mol)
    raise ValueError("fingerprint_type must be 'morgan' or 'maccs'.")


def _fragment_heavy_atoms(fragment_smiles: str) -> int:
    fragment = Chem.MolFromSmiles(fragment_smiles)
    if fragment is None:
        return 0
    return int(sum(atom.GetAtomicNum() > 1 for atom in fragment.GetAtoms()))


def _single_cut_fragments(mol: Chem.Mol) -> list[dict[str, Any]]:
    pattern = "[!#1]-!@[!#1]"
    candidates: list[dict[str, Any]] = []
    for core_mol, variable_mol in rdMMPA.FragmentMol(
        mol,
        minCuts=1,
        maxCuts=1,
        maxCutBonds=100,
        pattern=pattern,
        resultsAsMols=True,
    ):
        if variable_mol is None:
            continue
        if core_mol is None:
            fragments = Chem.GetMolFrags(variable_mol, asMols=True, sanitizeFrags=True)
            if len(fragments) != 2:
                continue
            ordered_fragments = sorted(
                fragments,
                key=lambda fragment: (
                    -sum(atom.GetAtomicNum() > 1 for atom in fragment.GetAtoms()),
                    Chem.MolToSmiles(fragment, canonical=True, isomericSmiles=True),
                ),
            )
            core_mol, variable_mol = ordered_fragments
        core = Chem.MolToSmiles(core_mol, canonical=True, isomericSmiles=True)
        variable = Chem.MolToSmiles(variable_mol, canonical=True, isomericSmiles=True)
        core_heavy = _fragment_heavy_atoms(core)
        variable_heavy = _fragment_heavy_atoms(variable)
        if variable_heavy > 13 or core_heavy < 2 * variable_heavy:
            continue
        candidates.append(
            {
                "core": core,
                "variable": variable,
                "core_heavy": core_heavy,
                "variable_heavy": variable_heavy,
            }
        )
    return sorted(candidates, key=lambda item: (-item["core_heavy"], item["core"], item["variable"]))


def _mmp_pair_map(compounds: pd.DataFrame) -> dict[tuple[int, int], dict[str, Any]]:
    by_core: dict[str, list[tuple[int, dict[str, Any]]]] = defaultdict(list)
    for index, row in compounds.iterrows():
        mol = Chem.MolFromSmiles(row["canonical_isomeric_smiles"])
        for candidate in _single_cut_fragments(mol):
            by_core[candidate["core"]].append((index, candidate))

    pair_candidates: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)
    for entries in by_core.values():
        for (index_1, fragment_1), (index_2, fragment_2) in combinations(entries, 2):
            if index_1 == index_2 or fragment_1["variable"] == fragment_2["variable"]:
                continue
            if abs(fragment_1["variable_heavy"] - fragment_2["variable_heavy"]) > 8:
                continue
            key = tuple(sorted((index_1, index_2)))
            ordered = (fragment_1, fragment_2) if key[0] == index_1 else (fragment_2, fragment_1)
            pair_candidates[key].append(
                {
                    "mmp_core": fragment_1["core"],
                    "mmp_core_heavy_atoms": fragment_1["core_heavy"],
                    "variable_fragment_1": ordered[0]["variable"],
                    "variable_fragment_2": ordered[1]["variable"],
                    "variable_heavy_atoms_1": ordered[0]["variable_heavy"],
                    "variable_heavy_atoms_2": ordered[1]["variable_heavy"],
                }
            )

    selected: dict[tuple[int, int], dict[str, Any]] = {}
    for key, candidates in pair_candidates.items():
        best = sorted(
            candidates,
            key=lambda item: (
                -item["mmp_core_heavy_atoms"],
                item["mmp_core"],
                item["variable_fragment_1"],
                item["variable_fragment_2"],
            ),
        )[0]
        fragment_1 = best["variable_fragment_1"]
        fragment_2 = best["variable_fragment_2"]
        best["mmp_transformation"] = f"{fragment_1}>>{fragment_2}"
        selected[key] = best
    return selected


def _minimum_absolute_interval_difference(
    lower_1: float, upper_1: float, lower_2: float, upper_2: float
) -> float:
    if upper_1 < lower_2:
        return float(lower_2 - upper_1)
    if upper_2 < lower_1:
        return float(lower_1 - upper_2)
    return 0.0


def _maximum_absolute_interval_difference(
    lower_1: float, upper_1: float, lower_2: float, upper_2: float
) -> float:
    candidates = [abs(lower_1 - upper_2), abs(upper_1 - lower_2)]
    return float(max(candidates)) if all(np.isfinite(candidates)) else np.inf


def _classify_interval(delta_lower: float, delta_upper: float, cliff_delta: float, noncliff_delta: float) -> str:
    if delta_lower >= cliff_delta:
        return "confirmed_cliff"
    if delta_upper <= noncliff_delta:
        return "confirmed_noncliff"
    if delta_lower > noncliff_delta and delta_upper < cliff_delta:
        return "intermediate"
    return "indeterminate_due_to_censoring"


def _structural_class(row_1: pd.Series, row_2: pd.Series, is_mmp: bool) -> tuple[str, str, str]:
    if row_1["connectivity_smiles"] == row_2["connectivity_smiles"]:
        return "chirality_cliff", "high", "Same connectivity with distinct isomeric identities."
    if is_mmp:
        return "single_site_mmp_cliff", "high", "Valid deterministic single-cut matched molecular pair."
    if row_1["scaffold_smiles"] and row_1["scaffold_smiles"] == row_2["scaffold_smiles"]:
        return "same_scaffold_r_group_cliff", "medium", "Shared Bemis-Murcko scaffold without a valid single-site MMP."
    if row_1["scaffold_smiles"] != row_2["scaffold_smiles"]:
        return "scaffold_change_cliff", "medium", "Different Bemis-Murcko scaffolds."
    return "unclassified_cliff", "low", "No stable structural category could be assigned."


def generate_activity_pairs(
    compounds_df: pd.DataFrame,
    cliff_delta: float = 2.0,
    noncliff_delta: float = 1.0,
    similarity_threshold: float = 0.80,
    fingerprint_type: str = "morgan",
    fingerprint_radius: int = 2,
    fingerprint_n_bits: int = 2048,
    use_chirality: bool = True,
    pair_mode: str = "both",
    sali_epsilon: float | None = None,
    similarity_tolerance: float = 1e-12,
    max_potential_pairs: int = 5_000_000,
) -> pd.DataFrame:
    """Generate comparable MMP and/or similarity pairs within each context.

    Args:
        compounds_df: Replicate-resolved compound table.
        cliff_delta: Minimum pActivity difference for a cliff.
        noncliff_delta: Maximum pActivity difference for a noncliff.
        similarity_threshold: Tanimoto threshold for similarity pairs and SAS regions.
        fingerprint_type: ``morgan`` or ``maccs``.
        fingerprint_radius: Morgan radius.
        fingerprint_n_bits: Morgan bit-vector length.
        use_chirality: Include chirality in Morgan invariants.
        pair_mode: ``mmp``, ``similarity``, or ``both``.
        sali_epsilon: Optional denominator floor for a separate regularized SALI.
        similarity_tolerance: Tolerance used to identify undefined SALI values.
        max_potential_pairs: Maximum exact pair comparisons allowed.

    Returns:
        One deterministic row per eligible compound pair.
    """
    if pair_mode not in {"mmp", "similarity", "both"}:
        raise ValueError("pair_mode must be 'mmp', 'similarity', or 'both'.")
    if not 0 <= noncliff_delta <= cliff_delta:
        raise ValueError("Require 0 <= noncliff_delta <= cliff_delta.")
    if not 0 <= similarity_threshold <= 1:
        raise ValueError("similarity_threshold must be between 0 and 1.")
    potential_pairs = int(
        sum(len(group) * (len(group) - 1) // 2 for _, group in compounds_df.groupby("context_id"))
    )
    if potential_pairs > max_potential_pairs:
        raise ValueError(
            f"Exact similarity search requires {potential_pairs:,} comparisons, exceeding "
            f"max_potential_pairs={max_potential_pairs:,}. Split contexts or set an explicit larger limit."
        )

    pair_records: list[dict[str, Any]] = []
    for context_id, context in compounds_df.groupby("context_id", sort=True):
        context = context.sort_values(["compound_id", "canonical_isomeric_smiles"]).reset_index(drop=True)
        mols = [Chem.MolFromSmiles(smiles) for smiles in context["canonical_isomeric_smiles"]]
        fingerprints = [
            _fingerprint(mol, fingerprint_type, fingerprint_radius, fingerprint_n_bits, use_chirality)
            for mol in mols
        ]
        mmp_map = _mmp_pair_map(context) if pair_mode in {"mmp", "both"} else {}

        pair_data: dict[tuple[int, int], dict[str, Any]] = {}
        if pair_mode in {"similarity", "both"}:
            for index_1, fingerprint in enumerate(fingerprints[:-1]):
                similarities = DataStructs.BulkTanimotoSimilarity(fingerprint, fingerprints[index_1 + 1 :])
                for offset, similarity in enumerate(similarities, start=index_1 + 1):
                    if similarity >= similarity_threshold:
                        pair_data[(index_1, offset)] = {"similarity": float(similarity)}
        for key in mmp_map:
            pair_data.setdefault(key, {})

        for (index_1, index_2), pair in sorted(pair_data.items()):
            row_1 = context.iloc[index_1]
            row_2 = context.iloc[index_2]
            if row_1["canonical_isomeric_smiles"] == row_2["canonical_isomeric_smiles"]:
                continue
            similarity = pair.get("similarity")
            if similarity is None:
                similarity = float(DataStructs.TanimotoSimilarity(fingerprints[index_1], fingerprints[index_2]))
            mmp = mmp_map.get((index_1, index_2), {})
            is_mmp = bool(mmp)
            exact = np.isfinite(row_1["pactivity"]) and np.isfinite(row_2["pactivity"])
            delta = float(abs(row_1["pactivity"] - row_2["pactivity"])) if exact else np.nan
            delta_lower = _minimum_absolute_interval_difference(
                row_1["pactivity_lower"], row_1["pactivity_upper"], row_2["pactivity_lower"], row_2["pactivity_upper"]
            )
            delta_upper = _maximum_absolute_interval_difference(
                row_1["pactivity_lower"], row_1["pactivity_upper"], row_2["pactivity_lower"], row_2["pactivity_upper"]
            )
            if exact:
                pair_class = "cliff" if delta >= cliff_delta else "noncliff" if delta <= noncliff_delta else "intermediate"
            else:
                pair_class = _classify_interval(delta_lower, delta_upper, cliff_delta, noncliff_delta)
            is_cliff = pair_class in {"cliff", "confirmed_cliff"}
            collision = bool(similarity >= 1 - similarity_tolerance)
            sali = np.nan if collision or not np.isfinite(delta) else float(delta / (1 - similarity))
            regularized_sali = (
                float(delta / max(1 - similarity, sali_epsilon))
                if sali_epsilon is not None and sali_epsilon > 0 and np.isfinite(delta)
                else np.nan
            )
            more_active = None
            direction = "indeterminate"
            if exact and row_1["pactivity"] != row_2["pactivity"]:
                more_active = row_1["compound_id"] if row_1["pactivity"] > row_2["pactivity"] else row_2["compound_id"]
                direction = f"toward_{more_active}"
            structural_class, confidence, reason = _structural_class(row_1, row_2, is_mmp)
            sas_region = (
                "activity_cliff" if similarity >= similarity_threshold and is_cliff
                else "smooth" if similarity >= similarity_threshold and not is_cliff
                else "uncertain" if is_cliff
                else "scaffold_hopping"
            )
            record = {
                "context_id": context_id,
                "compound_id_1": row_1["compound_id"],
                "compound_id_2": row_2["compound_id"],
                "canonical_isomeric_smiles_1": row_1["canonical_isomeric_smiles"],
                "canonical_isomeric_smiles_2": row_2["canonical_isomeric_smiles"],
                "pactivity_1": row_1["pactivity"],
                "pactivity_2": row_2["pactivity"],
                "pactivity_lower_1": row_1["pactivity_lower"],
                "pactivity_upper_1": row_1["pactivity_upper"],
                "pactivity_lower_2": row_2["pactivity_lower"],
                "pactivity_upper_2": row_2["pactivity_upper"],
                "similarity": similarity,
                "passes_similarity_threshold": bool(similarity >= similarity_threshold),
                "is_mmp": is_mmp,
                **{column: mmp.get(column, np.nan) for column in _PAIR_COLUMNS if column.startswith("mmp_") or column.startswith("variable_")},
                "delta_pactivity": delta,
                "delta_pactivity_lower": delta_lower,
                "delta_pactivity_upper": delta_upper,
                "pair_class": pair_class,
                "is_cliff": is_cliff,
                "cliff_by_mmp": bool(is_mmp and is_cliff),
                "cliff_by_similarity": bool(similarity >= similarity_threshold and is_cliff),
                "cliff_consensus": bool(is_mmp and similarity >= similarity_threshold and is_cliff),
                "potency_direction": direction,
                "more_active_compound_id": more_active,
                "activity_fold_change": float(10**delta) if np.isfinite(delta) else np.nan,
                "sali": sali,
                "regularized_sali": regularized_sali,
                "fingerprint_collision_or_stereoisomer": collision,
                "sas_region": sas_region,
                "structural_cliff_class": structural_class if is_cliff else "not_a_cliff",
                "structural_class_confidence": confidence if is_cliff else "not_applicable",
                "structural_class_reason": reason if is_cliff else "Pair is not classified as an activity cliff.",
            }
            pair_records.append(record)
    return pd.DataFrame(pair_records, columns=_PAIR_RESULT_COLUMNS)


def summarize_activity_cliffs(
    pairs_df: pd.DataFrame,
    compounds_df: pd.DataFrame,
    generator_min_cliffs: int = 5,
) -> dict[str, pd.DataFrame]:
    """Summarize activity cliffs by compound and experimental context.

    Args:
        pairs_df: Pair table from :func:`generate_activity_pairs`.
        compounds_df: Replicate-resolved compound table.
        generator_min_cliffs: Minimum incident cliffs for generator status.

    Returns:
        Dictionary containing ``compounds`` and ``contexts`` summary tables.
    """
    compound_rows: list[dict[str, Any]] = []

    def finite_median(values: pd.Series) -> float:
        numeric = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
        finite_values = numeric[np.isfinite(numeric)]
        return float(np.median(finite_values)) if len(finite_values) else np.nan

    for _, compound in compounds_df.iterrows():
        compound_id = compound["compound_id"]
        incident = pairs_df[
            (pairs_df.get("compound_id_1") == compound_id) | (pairs_df.get("compound_id_2") == compound_id)
        ] if not pairs_df.empty else pairs_df
        cliffs = incident[incident["is_cliff"]] if not incident.empty else incident
        transformations = pd.concat(
            [cliffs.get("mmp_transformation", pd.Series(dtype=object))], ignore_index=True
        ).dropna()
        compound_rows.append(
            {
                "context_id": compound["context_id"],
                "compound_id": compound_id,
                "canonical_isomeric_smiles": compound["canonical_isomeric_smiles"],
                "eligible_neighbor_count": int(len(incident)),
                "cliff_degree": int(len(cliffs)),
                "noncliff_degree": int(incident["pair_class"].isin(["noncliff", "confirmed_noncliff"]).sum()) if not incident.empty else 0,
                "cliff_fraction": float(len(cliffs) / len(incident)) if len(incident) else 0.0,
                "median_cliff_delta": finite_median(cliffs["delta_pactivity"]) if not cliffs.empty else np.nan,
                "max_cliff_delta": float(cliffs["delta_pactivity"].max()) if not cliffs.empty else np.nan,
                "median_cliff_similarity": finite_median(cliffs["similarity"]) if not cliffs.empty else np.nan,
                "n_unique_cliff_transformations": int(transformations.nunique()),
                "n_contexts_with_cliffs": int(cliffs["context_id"].nunique()) if not cliffs.empty else 0,
                "is_activity_cliff_generator": bool(len(cliffs) >= generator_min_cliffs),
            }
        )
    compound_summary = pd.DataFrame(compound_rows)

    context_rows: list[dict[str, Any]] = []
    for context_id, compounds in compounds_df.groupby("context_id", sort=True):
        pairs = pairs_df[pairs_df["context_id"] == context_id] if not pairs_df.empty else pairs_df
        cliffs = pairs[pairs["is_cliff"]] if not pairs.empty else pairs
        unique_cliff_compounds = set(cliffs.get("compound_id_1", [])) | set(cliffs.get("compound_id_2", []))
        n_noncliffs = int(pairs["pair_class"].isin(["noncliff", "confirmed_noncliff"]).sum()) if not pairs.empty else 0
        context_rows.append(
            {
                "context_id": context_id,
                "n_valid_compounds": int(len(compounds)),
                "n_unique_compounds": int(compounds["canonical_isomeric_smiles"].nunique()),
                "n_potential_pairs": int(len(compounds) * (len(compounds) - 1) // 2),
                "n_analyzed_pairs": int(len(pairs)),
                "n_mmp_pairs": int(pairs["is_mmp"].sum()) if not pairs.empty else 0,
                "n_similarity_pairs": int(pairs["passes_similarity_threshold"].sum()) if not pairs.empty else 0,
                "n_cliffs": int(len(cliffs)),
                "n_noncliffs": n_noncliffs,
                "n_intermediate": int(pairs["pair_class"].eq("intermediate").sum()) if not pairs.empty else 0,
                "n_indeterminate": int(pairs["pair_class"].eq("indeterminate_due_to_censoring").sum()) if not pairs.empty else 0,
                "cliff_prevalence": float(len(cliffs) / len(pairs)) if len(pairs) else np.nan,
                "n_cliff_compounds": len(unique_cliff_compounds),
                "cliff_to_smooth_ratio": float(len(cliffs) / n_noncliffs) if n_noncliffs else np.nan,
                "median_delta_pactivity": finite_median(pairs["delta_pactivity"]) if not pairs.empty else np.nan,
                "max_delta_pactivity": float(pairs["delta_pactivity"].max()) if not pairs.empty else np.nan,
                "median_similarity": finite_median(pairs["similarity"]) if not pairs.empty else np.nan,
                "median_sali": finite_median(pairs["sali"]) if not pairs.empty else np.nan,
            }
        )
    return {"compounds": compound_summary, "contexts": pd.DataFrame(context_rows)}


def detect_activity_cliffs(
    df: pd.DataFrame,
    smiles_col: str,
    compound_id_col: str,
    activity_col: str,
    activity_unit_col: str | None = None,
    activity_type_col: str | None = None,
    activity_qualifier_col: str | None = None,
    context_cols: list[str] | None = None,
    activity_scale: str = "concentration",
    cliff_delta: float = 2.0,
    noncliff_delta: float = 1.0,
    similarity_threshold: float = 0.80,
    fingerprint_type: str = "morgan",
    fingerprint_radius: int = 2,
    fingerprint_n_bits: int = 2048,
    use_chirality: bool = True,
    pair_mode: str = "both",
    replicate_policy: str = "median",
    replicate_conflict_threshold: float = 1.0,
    invalid_smiles_policy: str = "reject",
    invalid_activity_policy: str = "reject",
    sali_epsilon: float | None = None,
    generator_min_cliffs: int = 5,
    max_potential_pairs: int = 5_000_000,
    random_state: int = 42,
) -> dict[str, Any]:
    """Run reproducible activity-cliff detection on a molecular activity table.

    Args:
        df: Input molecular activity table.
        smiles_col: SMILES column.
        compound_id_col: Stable compound identifier column.
        activity_col: Activity or pActivity column.
        activity_unit_col: Optional concentration unit column.
        activity_type_col: Optional activity type included in context grouping.
        activity_qualifier_col: Optional censoring qualifier column.
        context_cols: Columns defining experimentally comparable contexts.
        activity_scale: ``concentration`` or an existing pActivity-like scale.
        cliff_delta: Minimum activity difference for cliffs.
        noncliff_delta: Maximum activity difference for noncliffs.
        similarity_threshold: Morgan/MACCS Tanimoto threshold.
        fingerprint_type: ``morgan`` or ``maccs``.
        fingerprint_radius: Morgan radius.
        fingerprint_n_bits: Morgan bit count.
        use_chirality: Include chirality in Morgan fingerprints.
        pair_mode: ``mmp``, ``similarity``, or ``both``.
        replicate_policy: ``median``, ``error``, or ``reject_conflicts``.
        replicate_conflict_threshold: pActivity range marking conflicts.
        invalid_smiles_policy: ``reject`` or ``error``.
        invalid_activity_policy: ``reject`` or ``error``.
        sali_epsilon: Optional denominator floor for regularized SALI.
        generator_min_cliffs: Minimum incident cliffs for generator status.
        max_potential_pairs: Maximum exact comparisons allowed.
        random_state: Recorded seed for reproducible downstream operations.

    Returns:
        Dictionary with pair, compound, context, rejected, inconsistency, and parameter data.
    """
    prepared, rejected, warnings = prepare_activity_data(
        df=df,
        smiles_col=smiles_col,
        compound_id_col=compound_id_col,
        activity_col=activity_col,
        activity_unit_col=activity_unit_col,
        activity_type_col=activity_type_col,
        activity_qualifier_col=activity_qualifier_col,
        context_cols=context_cols,
        activity_scale=activity_scale,
        invalid_smiles_policy=invalid_smiles_policy,
        invalid_activity_policy=invalid_activity_policy,
    )
    compounds, inconsistencies = summarize_activity_replicates(
        prepared,
        compound_id_col=compound_id_col,
        replicate_policy=replicate_policy,
        replicate_conflict_threshold=replicate_conflict_threshold,
    )
    pairs = generate_activity_pairs(
        compounds,
        cliff_delta=cliff_delta,
        noncliff_delta=noncliff_delta,
        similarity_threshold=similarity_threshold,
        fingerprint_type=fingerprint_type,
        fingerprint_radius=fingerprint_radius,
        fingerprint_n_bits=fingerprint_n_bits,
        use_chirality=use_chirality,
        pair_mode=pair_mode,
        sali_epsilon=sali_epsilon,
        max_potential_pairs=max_potential_pairs,
    )
    summaries = summarize_activity_cliffs(pairs, compounds, generator_min_cliffs=generator_min_cliffs)
    if compounds.empty or summaries["compounds"].empty:
        compound_summary = compounds.copy()
    else:
        compound_summary = compounds.merge(
            summaries["compounds"],
            on=["context_id", "compound_id", "canonical_isomeric_smiles"],
            how="left",
        )
    contexts = summaries["contexts"]
    if not contexts.empty:
        accepted_counts = prepared.groupby("context_id").size()
        rejected_counts = (
            rejected.groupby("context_id").size()
            if not rejected.empty and "context_id" in rejected
            else pd.Series(dtype=int)
        )
        input_counts = accepted_counts.add(rejected_counts, fill_value=0).rename("n_input_rows")
        contexts = contexts.merge(input_counts, on="context_id", how="left")
        contexts["n_rejected"] = contexts["context_id"].map(rejected_counts).fillna(0).astype(int)

    parameters = {
        "smiles_col": smiles_col,
        "compound_id_col": compound_id_col,
        "activity_col": activity_col,
        "activity_unit_col": activity_unit_col,
        "activity_type_col": activity_type_col,
        "activity_qualifier_col": activity_qualifier_col,
        "context_cols": list(context_cols or []),
        "activity_scale": activity_scale,
        "cliff_delta": cliff_delta,
        "noncliff_delta": noncliff_delta,
        "similarity_threshold": similarity_threshold,
        "fingerprint_type": fingerprint_type,
        "fingerprint_radius": fingerprint_radius,
        "fingerprint_n_bits": fingerprint_n_bits,
        "use_chirality": use_chirality,
        "pair_mode": pair_mode,
        "replicate_policy": replicate_policy,
        "replicate_conflict_threshold": replicate_conflict_threshold,
        "invalid_smiles_policy": invalid_smiles_policy,
        "invalid_activity_policy": invalid_activity_policy,
        "sali_epsilon": sali_epsilon,
        "generator_min_cliffs": generator_min_cliffs,
        "max_potential_pairs": max_potential_pairs,
        "random_state": random_state,
        "warnings": warnings,
    }
    return {
        "pairs": pairs,
        "compounds": compound_summary,
        "contexts": contexts,
        "rejected": rejected,
        "inconsistencies": inconsistencies,
        "parameters": parameters,
    }
