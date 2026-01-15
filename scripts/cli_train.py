#!/usr/bin/env python3
"""
CLI: Entrenamiento de modelos QSAR/QSPR (regresión o clasificación).

Ejemplo:
  python scripts/cli_train.py \
    --input data/features.csv \
    --target-col Activity \
    --task regression \
    --model-type random_forest \
    --output-dir models/qsr_run
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from pharmatoxai.data_io import load_data, validate_dataframe
from pharmatoxai.evaluation import (
    evaluate_classification_with_train,
    evaluate_regression_with_train,
)
from pharmatoxai.model_persistence import save_model
from pharmatoxai.splitting import stratified_split, random_split
from pharmatoxai.training import train_qsar_classification, train_qsar_regression


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Entrenar modelos QSAR con features precomputadas."
    )
    parser.add_argument("--input", required=True, help="Archivo con features.")
    parser.add_argument("--target-col", required=True, help="Columna objetivo.")
    parser.add_argument(
        "--task",
        choices=["regression", "classification"],
        default="regression",
        help="Tipo de tarea.",
    )
    parser.add_argument(
        "--model-type",
        default="random_forest",
        help="Tipo de modelo (según tarea).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Proporción de test.",
    )
    parser.add_argument(
        "--split",
        choices=["stratified", "random"],
        default="stratified",
        help="Estrategia de split.",
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Activar búsqueda de hiperparámetros.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Directorio para guardar el modelo y métricas.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=42,
        help="Semilla para reproducibilidad.",
    )
    return parser


def _select_features(df: pd.DataFrame, target_col: str) -> pd.DataFrame:
    numeric_df = df.select_dtypes(include=[np.number]).copy()
    if target_col in numeric_df.columns:
        numeric_df = numeric_df.drop(columns=[target_col])
    if numeric_df.empty:
        raise ValueError("No se encontraron columnas numéricas para entrenar.")
    return numeric_df


def _save_json(data: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    df = load_data(args.input)
    validate_dataframe(df)

    if args.target_col not in df.columns:
        raise ValueError(f"Target no encontrado: {args.target_col}")

    X = _select_features(df, args.target_col)
    y = df[args.target_col]

    if args.task == "regression":
        if args.split == "stratified":
            _, _, train_df, test_df = stratified_split(
                df, target_col=args.target_col, test_size=args.test_size, random_state=args.random_state
            )
            X_train = _select_features(train_df, args.target_col)
            y_train = train_df[args.target_col]
            X_test = _select_features(test_df, args.target_col)
            y_test = test_df[args.target_col]
        else:
            train_idx, test_idx, train_df, test_df = random_split(
                df, test_size=args.test_size, random_state=args.random_state
            )
            X_train = _select_features(train_df, args.target_col)
            y_train = train_df[args.target_col]
            X_test = _select_features(test_df, args.target_col)
            y_test = test_df[args.target_col]

        train_result = train_qsar_regression(
            X_train,
            y_train,
            model_type=args.model_type,
            tune=args.tune,
            search="grid" if args.tune else "none",
            random_state=args.random_state,
        )
        model = train_result["model"]

        metrics = evaluate_regression_with_train(
            model, X_train, y_train, X_test, y_test
        )
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=args.test_size,
            stratify=y,
            random_state=args.random_state,
        )
        train_result = train_qsar_classification(
            X_train,
            y_train,
            model_type=args.model_type,
            tune=args.tune,
            random_state=args.random_state,
            verbose=True,
        )
        model = train_result["model"]
        if "label_encoder" in train_result:
            model.label_encoder = train_result["label_encoder"]

        metrics = evaluate_classification_with_train(
            model, X_train, y_train, X_test, y_test
        )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    _save_json(metrics, output_dir / "metrics.json")
    print(f"[train] Métricas guardadas en {output_dir / 'metrics.json'}")

    save_model(
        model=model,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        output_path=str(output_dir),
        model_name="trained_model",
        feature_names=X_train.columns.tolist(),
        task_type=args.task,
    )
    print(f"[train] Modelo guardado en {output_dir / 'trained_model'}")


if __name__ == "__main__":
    main()
