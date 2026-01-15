#!/usr/bin/env python3
"""
CLI: EDA rápido para datasets QSAR/QSPR.

Ejemplo:
  python scripts/cli_eda.py \
    --input data/curated.csv \
    --smiles-col SMILES_clean \
    --target-col Activity \
    --output-dir reports/eda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from pharmatoxai.data_io import load_data, validate_dataframe
from pharmatoxai.eda import (
    basic_counts,
    configure_columns,
    detect_variable_type,
    summarize_categorical,
    summarize_continuous,
    target_summary,
    compute_scaffolds,
    scaffold_diversity,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Genera un resumen EDA básico para un dataset QSAR/QSPR."
    )
    parser.add_argument("--input", required=True, help="Ruta al archivo de entrada.")
    parser.add_argument("--smiles-col", default="SMILES", help="Columna de SMILES.")
    parser.add_argument("--target-col", default="Activity", help="Columna objetivo.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Directorio para guardar reportes (JSON/CSV).",
    )
    return parser


def _write_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    df = load_data(args.input)
    validate_dataframe(df)
    config = configure_columns(df, args.smiles_col, args.target_col)

    counts = basic_counts(df, config["smiles_col"], config["target_col"])
    summary = target_summary(df, config["target_col"])
    target_type = detect_variable_type(df[config["target_col"]])

    if target_type == "continuous":
        target_stats = summarize_continuous(df[config["target_col"]])
    else:
        target_stats = summarize_categorical(df[config["target_col"]])

    report = {
        "counts": counts,
        "target_summary": summary,
        "target_type": target_type,
        "target_stats": target_stats,
    }

    scaffold_series = compute_scaffolds(df[config["smiles_col"]])
    if not scaffold_series.empty:
        scaffold_metrics = scaffold_diversity(scaffold_series)
        report["scaffold_metrics"] = scaffold_metrics

    if args.output_dir:
        output_dir = Path(args.output_dir)
        _write_json(report, output_dir / "eda_summary.json")
        if not scaffold_series.empty:
            scaffold_series.to_frame().to_csv(
                output_dir / "scaffolds.csv", index=False
            )
        print(f"[eda] Reporte guardado en: {output_dir}")
    else:
        print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
