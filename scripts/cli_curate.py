#!/usr/bin/env python3
"""
CLI: Curación y estandarización de SMILES para PharmaToxAI.

Ejemplo:
  python scripts/cli_curate.py \
    --input data/raw_compounds.csv \
    --output data/curated_compounds.csv \
    --smiles-col SMILES \
    --target-col Activity
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from pharmatoxai.curation import standard_smiles
from pharmatoxai.data_io import load_data, validate_dataframe


def _save_dataframe(df: pd.DataFrame, output_path: str) -> None:
    path = Path(output_path)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Curar y estandarizar SMILES usando PharmaToxAI."
    )
    parser.add_argument("--input", required=True, help="Ruta al archivo de entrada.")
    parser.add_argument("--output", required=True, help="Ruta al archivo de salida.")
    parser.add_argument("--smiles-col", default="SMILES", help="Columna con SMILES.")
    parser.add_argument(
        "--target-col",
        default=None,
        help="Columna objetivo (para deduplicación por agregación).",
    )
    parser.add_argument(
        "--keep-stereo",
        action="store_true",
        help="Mantener estereoquímica en SMILES curados.",
    )
    parser.add_argument(
        "--neutralize",
        action="store_true",
        help="Neutralizar cargas durante la curación.",
    )
    parser.add_argument(
        "--no-deduplicate",
        action="store_true",
        help="No deduplicar SMILES canónicos.",
    )
    parser.add_argument(
        "--deduplicate-method",
        default="median",
        choices=["median", "mean"],
        help="Método de agregación para deduplicación.",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="Número de procesos para curación paralela.",
    )
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    df = load_data(args.input)
    validate_dataframe(df)

    curated = standard_smiles(
        df,
        smiles_col=args.smiles_col,
        target_col=args.target_col,
        keep_stereo=args.keep_stereo,
        neutralize=args.neutralize,
        deduplicate=not args.no_deduplicate,
        deduplicate_method=args.deduplicate_method,
        n_jobs=args.n_jobs,
    )

    _save_dataframe(curated, args.output)
    print(f"[curate] Archivo guardado en: {args.output}")
    print(f"[curate] Filas finales: {len(curated)}")


if __name__ == "__main__":
    main()
