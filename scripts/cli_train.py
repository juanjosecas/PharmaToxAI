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
from pharmatoxai.splitting import stratified_split, random_split, scaffold_split, scaffold_group_keys
from pharmatoxai.training import train_qsar_classification, train_qsar_regression
from pharmatoxai.multilabel import train_qsar_multilabel, evaluate_multilabel_model


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Entrenar modelos QSAR con features precomputadas."
    )
    parser.add_argument("--input", required=True, help="Archivo con features.")
    parser.add_argument("--target-col", help="Columna objetivo para regresión/clasificación.")
    parser.add_argument("--target-cols", nargs="+", help="Columnas binarias objetivo para multilabel.")
    parser.add_argument(
        "--task",
        choices=["regression", "classification", "multilabel_classification"],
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
        choices=["stratified", "random", "scaffold"],
        default="stratified",
        help="Estrategia de split.",
    )
    parser.add_argument(
        "--smiles-col",
        default=None,
        help="Columna de SMILES (usada por scaffold_split para compuestos acíclicos).",
    )
    parser.add_argument(
        "--mode",
        choices=["dev_cv", "final_eval"],
        default="dev_cv",
        help="Modo de ejecución: dev_cv (selección/tuning por CV sin evaluar hold-out) o final_eval (auditoría única sobre hold-out).",
    )
    parser.add_argument(
        "--split-manifest",
        default=None,
        help="Ruta al manifiesto JSON de split (por defecto <output-dir>/split_manifest.json).",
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

    if args.task == "multilabel_classification":
        if not args.target_cols or len(args.target_cols) < 2:
            parser.error("--target-cols needs at least two target names for multilabel.")
        if len(set(args.target_cols)) != len(args.target_cols):
            parser.error("--target-cols contains duplicates.")
        missing = set(args.target_cols) - set(df.columns)
        if missing:
            raise ValueError(f"Target columns not found: {sorted(missing)}")
        X = df.select_dtypes(include=[np.number]).drop(
            columns=args.target_cols + ([args.scaffold_col] if args.scaffold_col else []),
            errors="ignore"
        )
        if X.empty or set(X.columns).intersection(args.target_cols):
            raise ValueError("No valid numerical features, or targets included among features.")
        y = df[args.target_cols]
        if args.scaffold_col:
            if args.scaffold_col not in df.columns:
                raise ValueError(f"Scaffold column missing: {args.scaffold_col}")
            groups = scaffold_group_keys(
                df, scaffold_col=args.scaffold_col, smiles_col=args.smiles_col
            )
            train_idx, test_idx, _, _ = scaffold_split(
                df, scaffold_col=args.scaffold_col, smiles_col=args.smiles_col,
                test_size=args.test_size, random_state=args.random_state
            )
            if len(train_idx) == 0 or len(test_idx) == 0:
                raise ValueError("Scaffold split yielded an empty training or test set.")
            X_train, X_test = X.loc[train_idx], X.loc[test_idx]
            y_train, y_test = y.loc[train_idx], y.loc[test_idx]
            train_groups = groups.loc[train_idx]
            if set(train_groups).intersection(groups.loc[test_idx]):
                raise ValueError("Scaffold groups overlap between train and test.")
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=args.test_size, random_state=args.random_state
            )
            train_groups = None
        result = train_qsar_multilabel(
            X_train, y_train, model_type=args.model_type, cv=args.cv,
            tune=args.tune, random_state=args.random_state,
            groups=train_groups, n_iter=args.n_iter,
        )
        model = result["model"]
        evaluation = evaluate_multilabel_model(model, X_test, y_test)
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        import joblib
        joblib.dump(model, output_dir / "trained_model.joblib")
        _save_json(evaluation["metrics"], output_dir / "metrics.json")
        evaluation["per_label"].to_csv(output_dir / "metrics_per_label.csv")
        evaluation["predictions"].to_csv(output_dir / "predictions.csv")
        if evaluation["probabilities"] is not None:
            evaluation["probabilities"].to_csv(output_dir / "probabilities.csv")
        result["cv_summary"].to_csv(output_dir / "cv_summary.csv", index=False)
        _save_json({"task": args.task, "model_type": args.model_type,
                    "target_columns": args.target_cols, "feature_columns": list(X.columns),
                    "random_state": args.random_state, "cv": args.cv,
                    "split": "scaffold" if args.scaffold_col else "random",
                    "scaffold_col": args.scaffold_col, "smiles_col": args.smiles_col,
                    "performance_scope": "untouched_holdout",
                    "tuning": result["tuning"]}, output_dir / "metadata.json")
        print(f"[train] Multilabel results written to {output_dir}")
        return

    if not args.target_col:
        parser.error("--target-col is required for regression/classification.")
    if args.target_col not in df.columns:
        raise ValueError(f"Target no encontrado: {args.target_col}")

    X = _select_features(df, args.target_col)
    y = df[args.target_col]

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.split_manifest) if args.split_manifest else (output_dir / "split_manifest.json")

    if args.mode == "final_eval":
        if args.tune:
            raise ValueError("Tuning is forbidden in final_eval mode; use dev_cv for model/hyperparameter selection.")
        if not manifest_path.exists():
            raise FileNotFoundError(f"Split manifest not found: {manifest_path}. Run dev_cv first.")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        train_idx = pd.Index(manifest["train_idx"])
        test_idx = pd.Index(manifest["test_idx"])
        train_df = df.loc[train_idx]
        test_df = df.loc[test_idx]
        X_train = _select_features(train_df, args.target_col)
        y_train = train_df[args.target_col]
        X_test = _select_features(test_df, args.target_col)
        y_test = test_df[args.target_col]

        from pharmatoxai.model_persistence import load_model
        loaded = load_model(str(output_dir / "trained_model"))
        model = loaded["model"] if isinstance(loaded, dict) and "model" in loaded else loaded

        if args.task == "regression":
            metrics = evaluate_regression_with_train(model, X_train, y_train, X_test, y_test)
        else:
            metrics = evaluate_classification_with_train(model, X_train, y_train, X_test, y_test)

        _save_json(metrics, output_dir / "final_eval_metrics.json")
        print(f"[final_eval] Métricas finales guardadas en {output_dir / 'final_eval_metrics.json'}")
        return

    train_groups = None
    if args.split == "scaffold":
        if not args.scaffold_col:
            parser.error("--scaffold-col is required when --split scaffold is used.")
        groups = scaffold_group_keys(df, args.scaffold_col, smiles_col=args.smiles_col)
        train_idx, test_idx, train_df, test_df = scaffold_split(
            df,
            scaffold_col=args.scaffold_col,
            smiles_col=args.smiles_col,
            test_size=args.test_size,
            random_state=args.random_state,
        )
        train_groups = groups.loc[train_idx]
        if set(train_groups).intersection(groups.loc[test_idx]):
            raise ValueError("Scaffold groups overlap between train and test.")
    elif args.split == "stratified" and args.task == "regression":
        train_idx, test_idx, train_df, test_df = stratified_split(
            df, target_col=args.target_col, test_size=args.test_size, random_state=args.random_state
        )
    elif args.split == "stratified" and args.task == "classification":
        train_idx, test_idx = train_test_split(
            df.index, test_size=args.test_size, stratify=y, random_state=args.random_state
        )
        train_df, test_df = df.loc[train_idx], df.loc[test_idx]
    else:
        train_idx, test_idx, train_df, test_df = random_split(
            df, test_size=args.test_size, random_state=args.random_state
        )

    _save_json(
        {
            "split": args.split,
            "scaffold_col": args.scaffold_col,
            "smiles_col": args.smiles_col,
            "random_state": args.random_state,
            "test_size": args.test_size,
            "train_idx": train_idx.tolist(),
            "test_idx": test_idx.tolist(),
        },
        manifest_path,
    )

    X_train = _select_features(train_df, args.target_col)
    y_train = train_df[args.target_col]

    if args.task == "regression":
        train_result = train_qsar_regression(
            X_train,
            y_train,
            model_type=args.model_type,
            tune=args.tune,
            search="grid" if args.tune else "none",
            groups=train_groups,
            random_state=args.random_state,
        )
    else:
        train_result = train_qsar_classification(
            X_train,
            y_train,
            model_type=args.model_type,
            tune=args.tune,
            groups=train_groups,
            random_state=args.random_state,
            verbose=True,
        )
    model = train_result["model"]
    if args.task == "classification" and "label_encoder" in train_result:
        model.label_encoder = train_result["label_encoder"]

    cv_metrics = {
        "mode": "dev_cv",
        "split": args.split,
        "training": train_result.get("training", {}),
        "cv_results": train_result.get("cv_results", {}),
    }
    _save_json(cv_metrics, output_dir / "cv_metrics.json")
    print(f"[dev_cv] Métricas de CV guardadas en {output_dir / 'cv_metrics.json'} (hold-out bloqueado)")

    save_model(
        model=model,
        X_train=X_train,
        X_test=None,
        y_train=y_train,
        y_test=None,
        output_path=str(output_dir),
        model_name="trained_model",
        feature_names=X_train.columns.tolist(),
        task_type=args.task,
    )
    print(f"[dev_cv] Modelo guardado en {output_dir / 'trained_model'}")


if __name__ == "__main__":
    main()
