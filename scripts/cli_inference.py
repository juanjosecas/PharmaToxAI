#!/usr/bin/env python3
"""
CLI: Inferencia con modelos guardados de PharmaToxAI.

Ejemplo:
  python scripts/cli_inference.py \
    --model-path models/qsr_run/trained_model \
    --input data/new_features.csv \
    --output predictions.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pharmatoxai.data_io import load_data, validate_dataframe
from pharmatoxai.inference import load_and_predict


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generar predicciones con un modelo guardado."
    )
    parser.add_argument("--model-path", required=True, help="Ruta al modelo guardado.")
    parser.add_argument("--input", required=True, help="Archivo con features.")
    parser.add_argument("--output", required=True, help="Archivo de salida.")
    parser.add_argument(
        "--target-col",
        default=None,
        help="Columna objetivo (para métricas).",
    )
    parser.add_argument(
        "--return-proba",
        action="store_true",
        help="Retornar probabilidades si el modelo es clasificador.",
    )
    parser.add_argument(
        "--return-metrics",
        action="store_true",
        help="Calcular métricas si target_col está disponible.",
    )
    return parser


def _attach_probabilities(df: pd.DataFrame, proba: np.ndarray) -> pd.DataFrame:
    if proba is None:
        return df
    if proba.ndim == 1:
        df["proba"] = proba
        return df
    for idx in range(proba.shape[1]):
        df[f"proba_class_{idx}"] = proba[:, idx]
    return df


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    df = load_data(args.input)
    validate_dataframe(df)

    result = load_and_predict(
        model_path=args.model_path,
        data_path=args.input,
        target_col=args.target_col,
        return_proba=args.return_proba,
        return_metrics=args.return_metrics,
        verbose=True,
    )

    output_df = result["data"].copy()
    output_df["prediction"] = result["predictions"]
    output_df = _attach_probabilities(output_df, result.get("probabilities"))

    output_path = Path(args.output)
    if output_path.suffix.lower() == ".parquet":
        output_df.to_parquet(output_path, index=False)
    else:
        output_df.to_csv(output_path, index=False)

    print(f"[inference] Archivo guardado en: {args.output}")

    if "metrics" in result:
        print("[inference] Métricas:")
        for key, value in result["metrics"].items():
            if isinstance(value, float):
                print(f"  {key}: {value:.4f}")
            else:
                print(f"  {key}: {value}")


if __name__ == "__main__":
    main()
