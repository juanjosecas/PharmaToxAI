"""
Example: Using discretize_endpoint in a QSAR workflow.

This example demonstrates how to use the discretize_endpoint function
to convert continuous pharmacokinetic endpoints into classification
targets for QSAR modeling.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

# Add src to path for local testing (relative to script location)
script_dir = Path(__file__).parent
project_root = script_dir.parent
sys.path.insert(0, str(project_root / 'src'))

from pharmatoxai.discretization import discretize_endpoint


def example_basic_usage():
    """Basic usage examples for all three strategies."""
    print("\n" + "="*70)
    print("EXAMPLE 1: Basic Usage")
    print("="*70)
    
    # Example continuous endpoint data (e.g., clearance in mL/min/kg)
    clearance_values = [5.2, 12.8, 28.5, 35.7, 42.3, 55.8, 68.4, 75.2, 82.1, 95.6]
    
    print(f"\nOriginal continuous values (clearance):\n{clearance_values}\n")
    
    # Strategy 1: Binary classification
    binary_result = discretize_endpoint(
        clearance_values,
        strategy='binary',
        thresholds=[40],
        labels=['Low', 'High']
    )
    print(f"Binary (threshold=40): {list(binary_result)}")
    
    # Strategy 2: Multiclass classification
    multiclass_result = discretize_endpoint(
        clearance_values,
        strategy='multiclass',
        thresholds=[30, 60],
        labels=['Low', 'Medium', 'High']
    )
    print(f"Multiclass (30, 60):   {list(multiclass_result)}")
    
    # Strategy 3: Quantile-based
    quantile_result = discretize_endpoint(
        clearance_values,
        strategy='quantile',
        thresholds=[3],
        labels=['Q1', 'Q2', 'Q3']
    )
    print(f"Quantile (3 bins):     {list(quantile_result)}")


def example_admet_dataset():
    """Example with simulated ADMET endpoint data."""
    print("\n" + "="*70)
    print("EXAMPLE 2: ADMET Dataset with Multiple Endpoints")
    print("="*70)
    
    # Simulate ADMET data for 20 compounds
    np.random.seed(42)
    n_compounds = 20
    
    df = pd.DataFrame({
        'compound_id': [f'CPD_{i:03d}' for i in range(1, n_compounds + 1)],
        'clearance_ml_min_kg': np.random.uniform(5, 100, n_compounds),
        'half_life_hours': np.random.uniform(0.5, 12, n_compounds),
        'vd_L_kg': np.random.uniform(0.5, 5, n_compounds),
        'bioavailability_percent': np.random.uniform(10, 95, n_compounds),
        'protein_binding_percent': np.random.uniform(70, 99, n_compounds),
    })
    
    print("\nOriginal continuous ADMET data:")
    print(df.head(10))
    
    # Discretize clearance: High clearance = fast elimination (might be unfavorable)
    df['clearance_class'] = discretize_endpoint(
        df['clearance_ml_min_kg'],
        strategy='multiclass',
        thresholds=[30, 60],
        labels=['Low', 'Medium', 'High']
    )
    
    # Discretize half-life: Therapeutic relevance
    df['halflife_class'] = discretize_endpoint(
        df['half_life_hours'],
        strategy='binary',
        thresholds=[4],
        labels=['Short', 'Long']
    )
    
    # Discretize bioavailability using quantiles
    df['bioavail_quartile'] = discretize_endpoint(
        df['bioavailability_percent'],
        strategy='quantile',
        thresholds=[4]
    )
    
    print("\n\nDataset with discretized classifications:")
    print(df[['compound_id', 'clearance_ml_min_kg', 'clearance_class',
              'half_life_hours', 'halflife_class', 
              'bioavailability_percent', 'bioavail_quartile']].head(10))
    
    # Show class distributions
    print("\n\nClass distributions:")
    print(f"Clearance: {df['clearance_class'].value_counts().to_dict()}")
    print(f"Half-life: {df['halflife_class'].value_counts().to_dict()}")
    print(f"Bioavail:  {df['bioavail_quartile'].value_counts().to_dict()}")


def example_handling_missing_data():
    """Example showing NaN handling."""
    print("\n" + "="*70)
    print("EXAMPLE 3: Handling Missing Data")
    print("="*70)
    
    # Dataset with missing values (common in real ADMET data)
    df = pd.DataFrame({
        'compound': ['A', 'B', 'C', 'D', 'E', 'F'],
        'clearance': [15.5, np.nan, 35.2, 48.7, np.nan, 72.3],
        'half_life': [2.1, 4.5, np.nan, 8.2, 10.5, np.nan]
    })
    
    print("\nOriginal data with missing values:")
    print(df)
    
    # Discretize - NaN values are preserved
    df['clearance_class'] = discretize_endpoint(
        df['clearance'],
        strategy='binary',
        thresholds=[40],
        labels=['Low', 'High']
    )
    
    df['halflife_class'] = discretize_endpoint(
        df['half_life'],
        strategy='quantile',
        thresholds=[3]
    )
    
    print("\n\nAfter discretization (NaN preserved):")
    print(df)
    
    print(f"\nMissing values in original clearance: {df['clearance'].isna().sum()}")
    print(f"Missing values in clearance_class:    {df['clearance_class'].isna().sum()}")


def example_qsar_workflow():
    """Example showing discretization in context of QSAR workflow."""
    print("\n" + "="*70)
    print("EXAMPLE 4: Integration with QSAR Workflow")
    print("="*70)
    
    # Simulated dataset with SMILES and continuous endpoint
    df = pd.DataFrame({
        'SMILES': [
            'CCO',  # Ethanol
            'CC(C)O',  # Isopropanol
            'c1ccccc1O',  # Phenol
            'CC(=O)O',  # Acetic acid
            'CC(=O)Oc1ccccc1C(=O)O',  # Aspirin
            'CN1C=NC2=C1C(=O)N(C(=O)N2C)C',  # Caffeine
            'c1ccc(cc1)CO',  # Benzyl alcohol
            'c1ccc2c(c1)cccc2',  # Naphthalene
        ],
        'logP': [1.2, 1.5, 2.3, 1.8, 3.5, 4.2, 2.1, 4.0],
        'clearance': [45.2, 52.8, 28.5, 38.7, 18.3, 12.5, 35.2, 22.1]
    })
    
    print("\nOriginal dataset with continuous clearance:")
    print(df)
    
    # Convert continuous clearance to binary classification target
    # Low clearance (< 30) is desirable for longer drug exposure
    df['clearance_target'] = discretize_endpoint(
        df['clearance'],
        strategy='binary',
        thresholds=[30],
        labels=['Favorable', 'Unfavorable']
    )
    
    print("\n\nDataset ready for classification QSAR:")
    print(df[['SMILES', 'clearance', 'clearance_target']])
    
    print("\n\nTarget distribution:")
    print(df['clearance_target'].value_counts())
    
    print("\n\nNext steps in QSAR workflow:")
    print("1. Generate molecular descriptors or fingerprints from SMILES")
    print("2. Split data (stratified by clearance_target)")
    print("3. Train classification model (e.g., Random Forest, XGBoost)")
    print("4. Evaluate with metrics like accuracy, ROC-AUC, precision/recall")


def example_custom_thresholds():
    """Example showing how to choose thresholds based on domain knowledge."""
    print("\n" + "="*70)
    print("EXAMPLE 5: Domain-Driven Threshold Selection")
    print("="*70)
    
    # Clinical pharmacokinetic data
    df = pd.DataFrame({
        'compound': [f'Drug_{i}' for i in range(1, 16)],
        'half_life_hours': [0.5, 1.2, 2.5, 3.8, 5.2, 6.5, 8.1, 10.5, 
                           12.3, 15.7, 18.2, 20.5, 24.8, 30.2, 36.5]
    })
    
    print("\nHalf-life data for drug candidates:")
    print(df)
    
    # Clinical interpretation based thresholds:
    # < 4h: Too short (frequent dosing)
    # 4-12h: Optimal (QD or BID dosing)
    # 12-24h: Long (QD dosing)
    # > 24h: Very long (potential accumulation risk)
    
    df['dosing_category'] = discretize_endpoint(
        df['half_life_hours'],
        strategy='multiclass',
        thresholds=[4, 12, 24],
        labels=['Too_Short', 'Optimal', 'Long', 'Very_Long']
    )
    
    print("\n\nClinically relevant categories:")
    print(df)
    
    print("\n\nCategory distribution:")
    print(df['dosing_category'].value_counts())
    
    print("\n\nClinical interpretation:")
    print("- Too_Short: May require > BID dosing (undesirable)")
    print("- Optimal:   Suitable for QD or BID dosing")
    print("- Long:      Once-daily dosing possible")
    print("- Very_Long: Risk of accumulation, monitor closely")


def main():
    """Run all examples."""
    print("\n" + "#"*70)
    print("# discretize_endpoint - Usage Examples")
    print("#"*70)
    
    example_basic_usage()
    example_admet_dataset()
    example_handling_missing_data()
    example_qsar_workflow()
    example_custom_thresholds()
    
    print("\n" + "#"*70)
    print("# Examples completed successfully!")
    print("#"*70)
    print("\nKey takeaways:")
    print("- Use 'binary' for simple two-class problems")
    print("- Use 'multiclass' with domain-driven thresholds")
    print("- Use 'quantile' for data-driven equal-frequency bins")
    print("- NaN values are always preserved")
    print("- Easy integration with pandas DataFrames")
    print("- Labels make results interpretable")


if __name__ == "__main__":
    main()
