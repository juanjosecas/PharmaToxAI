#!/usr/bin/env python3
"""
CLI: Generación de features (fingerprints/descriptores) para PharmaToxAI.

Ejemplo:
  python scripts/cli_featurize.py \
    --input data/curated.csv \
    --output data/features.csv \
    --smiles-col SMILES_clean \
    --feature-type morgan
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pharmatoxai.curation import standard_smiles
from pharmatoxai.data_io import load_data, validate_dataframe
from pharmatoxai.featurization import (
    calculate_descriptors_dataframe,
    generate_fingerprints_dataframe,
)


def _save_dataframe(df: pd.DataFrame, output_path: str) -> None:
    path = Path(output_path)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generar fingerprints o descriptores moleculares."
    )
    parser.add_argument("--input", required=True, help="Ruta al archivo de entrada.")
    parser.add_argument("--output", required=True, help="Ruta al archivo de salida.")
    parser.add_argument("--smiles-col", default="SMILES", help="Columna con SMILES.")
    parser.add_argument(
        "--feature-type",
        default="morgan",
        choices=["morgan", "maccs", "rdkit", "rdkit-all"],
        help="Tipo de features a generar.",
    )
    parser.add_argument(
        "--radius",
        type=int,
        default=2,
        help="Radio para Morgan fingerprints.",
    )
    parser.add_argument(
        "--n-bits",
        type=int,
        default=2048,
        help="Número de bits para Morgan fingerprints.",
    )
    parser.add_argument(
        "--standardize",
        action="store_true",
        help="Estandarizar SMILES antes de featurizar.",
    )
    parser.add_argument(
        "--target-col",
        default=None,
        help="Columna objetivo a conservar en la salida.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    df = load_data(args.input)
    validate_dataframe(df)

    smiles_col = args.smiles_col
    if args.standardize:
        df = standard_smiles(df, smiles_col=args.smiles_col, target_col=args.target_col)
        smiles_col = "SMILES_clean"

    if args.feature_type in {"morgan", "maccs"}:
        feature_df = generate_fingerprints_dataframe(
            df,
            smiles_col=smiles_col,
            radius=args.radius,
            n_bits=args.n_bits,
            fp_type=args.feature_type,
        )
    else:
        feature_df = calculate_descriptors_dataframe(
            df,
            smiles_col=smiles_col,
            use_all_rdkit_descriptors=(args.feature_type == "rdkit-all"),
        )

    if args.target_col and args.target_col in df.columns:
        feature_df[args.target_col] = df[args.target_col].values

    _save_dataframe(feature_df, args.output)
    print(f"[featurize] Archivo guardado en: {args.output}")
    print(f"[featurize] Filas finales: {len(feature_df)}")


if __name__ == "__main__":
    main()
