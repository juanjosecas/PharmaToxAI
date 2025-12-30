"""
Basic example demonstrating PharmaToxAI functionality.

This script shows a minimal workflow for QSAR modeling.
"""

import sys
sys.path.insert(0, '.')

import pandas as pd
import numpy as np

from pharmatoxai.standardize import stdsmi
from pharmatoxai.fingerprints import generate_fingerprints_dataframe
from pharmatoxai.descriptors import calculate_descriptors_dataframe
from pharmatoxai.splitting import stratified_split
from pharmatoxai.training import train_model
from pharmatoxai.evaluation import evaluate_model

def main():
    """Run a basic QSAR workflow example."""
    
    print("=" * 60)
    print("PharmaToxAI - Basic Example")
    print("=" * 60)
    
    # Create example dataset
    print("\n1. Creating example dataset...")
    data = {
        'SMILES': [
            'CCO',  # Ethanol
            'CC(C)O',  # Isopropanol
            'c1ccccc1',  # Benzene
            'c1ccccc1O',  # Phenol
            'CC(=O)O',  # Acetic acid
            'CC(=O)Oc1ccccc1C(=O)O',  # Aspirin
            'CN1C=NC2=C1C(=O)N(C(=O)N2C)C',  # Caffeine
            'CC(C)Cc1ccc(cc1)C(C)C(=O)O',  # Ibuprofen
            'c1ccc2c(c1)ccc3c2ccc4c3cccc4',  # Tetracene
            'c1ccc(cc1)c2ccccc2',  # Biphenyl
            'c1ccc(cc1)CO',  # Benzyl alcohol
            'CC(C)CCO',  # Isopentanol
            'c1ccc(cc1)N',  # Aniline
            'CC(=O)c1ccccc1',  # Acetophenone
            'c1ccc2c(c1)cccc2',  # Naphthalene
        ],
        'Activity': [1.2, 1.5, 2.0, 2.3, 1.8, 3.5, 4.2, 3.8, 5.1, 4.5, 2.1, 1.6, 2.8, 3.2, 4.0]
    }
    df = pd.DataFrame(data)
    print(f"   Created dataset with {len(df)} molecules")
    
    # Curate SMILES
    print("\n2. Curating SMILES...")
    df_curated = stdsmi(df, smiles_col='SMILES', verbose=True)
    
    # Generate fingerprints
    print("\n3. Generating Morgan fingerprints...")
    df_features = generate_fingerprints_dataframe(
        df_curated,
        smiles_col='SMILES_clean',
        radius=2,
        n_bits=2048,
        type='morgan'
    )
    
    # Prepare features and target
    print("\n4. Preparing features and target...")
    feature_columns = [col for col in df_features.columns if col.startswith('MorganFP_')]
    X = df_features[feature_columns]
    y = df_features['Activity']
    print(f"   Feature matrix shape: {X.shape}")
    print(f"   Target vector shape: {y.shape}")
    
    # Split data
    print("\n5. Splitting data (stratified)...")
    train_idx, test_idx, train_df, test_df = stratified_split(
        df_features, target_col='Activity', test_size=0.2, n_bins=3, random_state=42
    )
    
    # Extract features and target for train/test
    feature_columns = [col for col in df_features.columns if col.startswith('MorganFP_')]
    X_train = train_df[feature_columns]
    y_train = train_df['Activity']
    X_test = test_df[feature_columns]
    y_test = test_df['Activity']
    
    # Train model
    print("\n6. Training XGBoost model...")
    model = train_model(
        X_train, y_train,
        model_type='xgboost',
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1
    )
    
    # Evaluate model
    print("\n7. Evaluating model on test set...")
    metrics = evaluate_model(model, X_test, y_test)
    
    print("\nMetrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    print("\n" + "=" * 60)
    print("Example completed successfully!")
    print("=" * 60)
    print("\nNext steps:")
    print("- Load your own dataset")
    print("- Explore the Jupyter notebooks in notebooks/")
    print("- Try different feature types and models")
    print("- Experiment with hyperparameter tuning")
    
    return metrics

if __name__ == "__main__":
    main()
