"""
High-level workflow functions for rapid QSAR model development.

This module provides integrated workflows that combine multiple steps
(curation, featurization, training, evaluation) for quick prototyping
and exploration of new datasets.

Inspired by the workflow patterns in first_code_idea notebooks.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, Any, Optional, List


def quick_qsar_workflow(
    df: pd.DataFrame,
    smiles_col: str = "SMILES",
    target_col: str = "Activity",
    model_type: str = "xgboost",
    test_size: float = 0.2,
    fingerprint_type: str = "morgan",
    fp_radius: int = 2,
    fp_n_bits: int = 2048,
    tune: bool = True,
    transform_target: bool = True,
    transform_method: Optional[str] = None,
    split_method: str = "stratified",  # "stratified" or "scaffold"
    show_plots: bool = True,
    save_report: Optional[str] = None,
    random_state: int = 42,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Rapid QSAR workflow: Curation → Featurization → Split → Train → Evaluate.
    
    This function automates the complete QSAR modeling pipeline for quick
    assessment of new datasets. Ideal for exploratory analysis and prototyping.
    
    Pipeline:
    1. SMILES standardization and validation
    2. Fingerprint generation
    3. Train/test splitting
    4. Model training with hyperparameter tuning
    5. Model evaluation with metrics and plots
    
    Args:
        df: DataFrame with SMILES and target columns
        smiles_col: Name of SMILES column
        target_col: Name of target column (continuous for regression)
        model_type: Model type ('xgboost', 'random_forest', 'lasso', 'svr', 'lgbm')
        test_size: Fraction of data for test set (0.0-1.0)
        fingerprint_type: Type of fingerprint ('morgan', 'rdkit', 'maccs')
        fp_radius: Radius for Morgan fingerprints
        fp_n_bits: Number of bits for fingerprints
        tune: If True, perform GridSearchCV hyperparameter tuning
        transform_target: If True, apply target transformation
        transform_method: Target transformation method (None for auto-selection)
        split_method: Data splitting method ('stratified' or 'scaffold')
        show_plots: If True, display evaluation plots
        save_report: If provided, save report to this path (PDF or HTML)
        random_state: Random seed for reproducibility
        verbose: If True, print progress information
    
    Returns:
        Dictionary containing:
        - 'model': Trained model
        - 'metrics': Dict with R², RMSE, MAE, etc.
        - 'data': Dict with train/test splits
        - 'predictions': Dict with y_pred, residuals, etc.
        - 'report_path': Path to saved report (if save_report provided)
        
    Example:
        >>> import pandas as pd
        >>> from pharmatoxai.workflows import quick_qsar_workflow
        >>> 
        >>> df = pd.read_csv('my_data.csv')
        >>> results = quick_qsar_workflow(
        ...     df, 
        ...     smiles_col='SMILES',
        ...     target_col='LogS',
        ...     model_type='xgboost',
        ...     show_plots=True
        ... )
        >>> 
        >>> print(f"R² = {results['metrics']['r2']:.3f}")
        >>> print(f"RMSE = {results['metrics']['rmse']:.3f}")
        >>> model = results['model']
    """
    if verbose:
        print("=" * 70)
        print("QUICK QSAR WORKFLOW")
        print("=" * 70)
        print(f"Dataset: {len(df)} samples")
        print(f"Model type: {model_type}")
        print(f"Fingerprint: {fingerprint_type} (radius={fp_radius}, n_bits={fp_n_bits})")
        print(f"Split method: {split_method} (test_size={test_size})")
        print("=" * 70)
    
    from rdkit.Chem.Scaffolds import MurckoScaffold
    # Import required modules
    from pharmatoxai.curation import standard_smiles
    from pharmatoxai.training import train_qsar_model
    from pharmatoxai.evaluation import evaluate_model
    from pharmatoxai.splitting import stratified_split, scaffold_split, scaffold_group_keys
    from pharmatoxai.featurization import generate_fingerprints_dataframe
    
    # Step 1: SMILES Standardization
    if verbose:
        print("\n[1/5] Standardizing SMILES...")
    
    df_clean = standard_smiles(
        df,
        smiles_col=smiles_col,
        keep_stereo=True,
        neutral=False,
    )
    clean_smiles_col = "SMILES_clean"
    
    if verbose:
        print(f"  [OK] Valid SMILES: {len(df_clean)}/{len(df)} ({100*len(df_clean)/len(df):.1f}%)")
    
    # Step 2: Fingerprint Generation
    if verbose:
        print(f"\n[2/5] Generating {fingerprint_type} fingerprints...")
    
    df_feat = generate_fingerprints_dataframe(
        df_clean,
        smiles_col=clean_smiles_col,
        radius=fp_radius,
        n_bits=fp_n_bits,
        fp_type=fingerprint_type,
    )
    
    # Add target column
    df_feat[target_col] = df_clean[target_col]
    
    if verbose:
        print(f"  [OK] Generated {df_feat.shape[1]-1} features")
    
    # Step 3: Train/Test Split
    if verbose:
        print(f"\n[3/5] Splitting data ({split_method} split)...")
    
    groups_train = None
    if split_method == "stratified":
        train_idx, test_idx, train_df, test_df = stratified_split(
            df_feat,
            target_col=target_col,
            test_size=test_size,
            n_bins=5,
            random_state=random_state,
        )
    elif split_method == "scaffold":
        df_clean = df_clean.loc[df_feat.index].copy()
        df_clean["_workflow_scaffold"] = df_clean[clean_smiles_col].apply(
            lambda s: MurckoScaffold.MurckoScaffoldSmilesFromSmiles(s)
        )
        train_idx, test_idx, train_df, test_df = scaffold_split(
            df_clean,
            scaffold_col="_workflow_scaffold",
            smiles_col=clean_smiles_col,
            test_size=test_size,
            random_state=random_state,
        )
        # Re-index feature matrix
        train_df = df_feat.loc[train_idx]
        test_df = df_feat.loc[test_idx]
        if tune:
            groups_train = scaffold_group_keys(
                df_clean, "_workflow_scaffold", smiles_col=clean_smiles_col
            ).loc[train_idx]
            if groups_train.nunique() < 2:
                raise ValueError("Scaffold tuning needs at least two training groups; use tune=False or review the split")
    else:
        raise ValueError(f"Unknown split_method: {split_method}")
    
    # Prepare X, y
    feature_cols = [c for c in df_feat.columns if c.startswith(('MorganFP_', 'RDKitFP_', 'MACCS_'))]
    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]
    
    if verbose:
        print(f"  [OK] Train: {len(X_train)} samples")
        print(f"  [OK] Test: {len(X_test)} samples")
    
    # Step 4: Model Training
    if verbose:
        print(f"\n[4/5] Training {model_type} model...")
    
    group_kwargs = ({"groups": groups_train, "cv": min(5, groups_train.nunique())}
                    if groups_train is not None else {})
    train_result = train_qsar_model(
        X=X_train,
        y=y_train,
        model_type=model_type,
        tune=tune,
        target_transform=transform_method if transform_target else None,
        run_rfe=False,
        random_state=random_state,
        **group_kwargs,
    )
    model = train_result["model"] if isinstance(train_result, dict) else train_result
    
    # Step 5: Evaluation
    if verbose:
        print(f"\n[5/5] Evaluating model...")
    
    raw_metrics = evaluate_model(model, X_test, y_test)
    y_pred = model.predict(X_test)
    metrics = {
        "r2": raw_metrics["R2"],
        "rmse": raw_metrics["RMSE"],
        "mae": raw_metrics["MAE"],
        "mape": raw_metrics["MAPE"],
        "max_error": float(np.max(np.abs(y_test.values - y_pred))),
    }
    
    if verbose:
        print("\n" + "=" * 70)
        print("EVALUATION RESULTS")
        print("=" * 70)
        print(f"R² = {metrics['r2']:.4f}")
        print(f"RMSE = {metrics['rmse']:.4f}")
        print(f"MAE = {metrics['mae']:.4f}")
        print(f"MAPE = {metrics['mape']:.2f}%")
        print("=" * 70)
    
    # Calculate residuals
    residuals = y_test - y_pred
    
    # Create plots if requested
    if show_plots:
        _create_evaluation_plots(y_test, y_pred, residuals)
    
    # Save report if requested
    report_path = None
    if save_report:
        report_path = _save_qsar_report(
            save_report, model, metrics, y_test, y_pred, residuals,
            df_clean, smiles_col, target_col, model_type, split_method
        )
        if verbose:
            print(f"\n[OK] Report saved to: {report_path}")
    
    # Return results
    return {
        'model': model,
        'metrics': metrics,
        'data': {
            'X_train': X_train,
            'y_train': y_train,
            'X_test': X_test,
            'y_test': y_test,
            'train_df': train_df,
            'test_df': test_df,
            'feature_cols': feature_cols,
        },
        'predictions': {
            'y_pred': y_pred,
            'residuals': residuals,
        },
        'report_path': report_path,
    }


def _create_evaluation_plots(y_test: pd.Series, y_pred: np.ndarray, residuals: np.ndarray):
    """Create standard evaluation plots for regression."""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # Plot 1: Predicted vs Actual
    axes[0].scatter(y_test, y_pred, alpha=0.6, edgecolors='k', linewidth=0.5)
    axes[0].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                 'r--', lw=2, label='Perfect prediction')
    axes[0].set_xlabel('Actual', fontsize=12)
    axes[0].set_ylabel('Predicted', fontsize=12)
    axes[0].set_title('Predicted vs Actual', fontsize=14, fontweight='bold')
    axes[0].legend()
    axes[0].grid(alpha=0.3)
    
    # Plot 2: Residuals vs Predicted
    axes[1].scatter(y_pred, residuals, alpha=0.6, edgecolors='k', linewidth=0.5)
    axes[1].axhline(y=0, color='r', linestyle='--', lw=2)
    axes[1].set_xlabel('Predicted', fontsize=12)
    axes[1].set_ylabel('Residuals', fontsize=12)
    axes[1].set_title('Residual Plot', fontsize=14, fontweight='bold')
    axes[1].grid(alpha=0.3)
    
    # Plot 3: Residuals Distribution
    axes[2].hist(residuals, bins=30, alpha=0.7, edgecolor='black')
    axes[2].axvline(x=0, color='r', linestyle='--', lw=2, label='Zero error')
    axes[2].set_xlabel('Residuals', fontsize=12)
    axes[2].set_ylabel('Frequency', fontsize=12)
    axes[2].set_title('Residuals Distribution', fontsize=14, fontweight='bold')
    axes[2].legend()
    axes[2].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def _save_qsar_report(
    path: str, model, metrics, y_test, y_pred, residuals,
    df, smiles_col, target_col, model_type, split_method
):
    """Save QSAR workflow report to file."""
    # Simple text report for now (can be enhanced to PDF/HTML later)
    import os
    
    ext = os.path.splitext(path)[1].lower()
    
    if ext == '.txt' or ext == '':
        # Text report
        report_path = path if ext else f"{path}.txt"
        
        with open(report_path, 'w') as f:
            f.write("=" * 70 + "\n")
            f.write("QSAR MODEL REPORT\n")
            f.write("=" * 70 + "\n\n")
            
            f.write("DATASET INFORMATION\n")
            f.write(f"  Total samples: {len(df)}\n")
            f.write(f"  SMILES column: {smiles_col}\n")
            f.write(f"  Target column: {target_col}\n")
            f.write(f"  Split method: {split_method}\n\n")
            
            f.write("MODEL INFORMATION\n")
            f.write(f"  Model type: {model_type}\n")
            f.write(f"  Model class: {type(model).__name__}\n\n")
            
            f.write("EVALUATION METRICS (Test Set)\n")
            f.write(f"  R² = {metrics['r2']:.4f}\n")
            f.write(f"  RMSE = {metrics['rmse']:.4f}\n")
            f.write(f"  MAE = {metrics['mae']:.4f}\n")
            f.write(f"  MAPE = {metrics['mape']:.2f}%\n")
            f.write(f"  Max Error = {metrics['max_error']:.4f}\n\n")
            
            f.write("RESIDUALS STATISTICS\n")
            f.write(f"  Mean: {residuals.mean():.4f}\n")
            f.write(f"  Std: {residuals.std():.4f}\n")
            f.write(f"  Min: {residuals.min():.4f}\n")
            f.write(f"  Max: {residuals.max():.4f}\n\n")
            
            f.write("=" * 70 + "\n")
        
        return report_path
    
    else:
        raise ValueError(f"Unsupported report format: {ext}. Use .txt")


def compare_models_visual(
    models_dict: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    metrics: List[str] = None,
    show_plot: bool = True,
) -> pd.DataFrame:
    """
    Visual comparison of multiple trained models.
    
    Creates comparison plots and metrics table for model selection.
    
    Args:
        models_dict: Dictionary with model names as keys and trained models as values
        X_test: Test features
        y_test: Test targets
        metrics: List of metrics to compare (default: ['r2', 'rmse', 'mae'])
        show_plot: If True, display comparison plots
    
    Returns:
        DataFrame with comparison metrics
        
    Example:
        >>> from pharmatoxai.workflows import compare_models_visual
        >>> models = {
        ...     'xgboost': xgb_model,
        ...     'random_forest': rf_model,
        ...     'lasso': lasso_model
        ... }
        >>> comparison = compare_models_visual(models, X_test, y_test)
        >>> print(comparison)
    """
    from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
    
    if metrics is None:
        metrics = ['r2', 'rmse', 'mae']
    
    # Evaluate all models
    results = {}
    predictions = {}
    
    for name, model in models_dict.items():
        y_pred = model.predict(X_test)
        predictions[name] = y_pred
        
        results[name] = {
            'r2': r2_score(y_test, y_pred),
            'rmse': np.sqrt(mean_squared_error(y_test, y_pred)),
            'mae': mean_absolute_error(y_test, y_pred),
        }
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(results).T
    comparison_df = comparison_df.round(4)
    
    # Sort by R² (descending)
    comparison_df = comparison_df.sort_values('r2', ascending=False)
    
    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    print(comparison_df.to_string())
    print("=" * 70)
    
    # Create plots if requested
    if show_plot:
        n_models = len(models_dict)
        fig, axes = plt.subplots(1, min(n_models, 3), figsize=(6*min(n_models, 3), 5))
        
        if n_models == 1:
            axes = [axes]
        
        for i, (name, y_pred) in enumerate(predictions.items()):
            if i >= 3:
                break  # Max 3 plots
            
            axes[i].scatter(y_test, y_pred, alpha=0.6, edgecolors='k', linewidth=0.5)
            axes[i].plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 
                        'r--', lw=2, label='Perfect')
            axes[i].set_xlabel('Actual')
            axes[i].set_ylabel('Predicted')
            axes[i].set_title(f'{name}\nR²={results[name]["r2"]:.3f}', fontweight='bold')
            axes[i].legend()
            axes[i].grid(alpha=0.3)
        
        plt.tight_layout()
        plt.show()
    
    return comparison_df
