"""
Example usage of new functions added from PR #42 recommendations.

This script demonstrates the 7 new functions that extend PharmaToxAI
with capabilities from the first_code_idea prototypes:
1. cas_to_smiles() - Convert CAS numbers to SMILES
2. calculate_basic_descriptors_dataframe() - Quick 11-descriptor calculation
3. detect_categorical_columns() - Automatic variable type detection
4. diagnose_class_imbalance() - Class imbalance analysis
5. quick_chemical_space_eda() - Rapid chemical space visualization
6. load_tdc_dataset() - TDC dataset loading
7. list_tdc_datasets() - List available TDC datasets
"""

import pandas as pd
import numpy as np
import sys

# Add src to path for development
sys.path.insert(0, 'src')

print("=" * 70)
print("PharmaToxAI - New Functions Demonstration")
print("=" * 70)

# ============================================================================
# Example 1: Calculate Basic Descriptors for Quick EDA
# ============================================================================
print("\n1. CALCULATE BASIC DESCRIPTORS")
print("-" * 70)

from pharmatoxai import calculate_basic_descriptors_dataframe

# Sample dataset
df_molecules = pd.DataFrame({
    'SMILES': [
        'CCO',           # Ethanol
        'c1ccccc1',      # Benzene
        'CC(C)O',        # Isopropanol
        'CC(=O)O',       # Acetic acid
        'c1ccccc1O',     # Phenol
    ],
    'Name': ['Ethanol', 'Benzene', 'Isopropanol', 'Acetic acid', 'Phenol']
})

print("Input molecules:")
print(df_molecules[['Name', 'SMILES']])

# Calculate 11 basic descriptors
df_with_desc = calculate_basic_descriptors_dataframe(df_molecules, smiles_col='SMILES')

print("\nCalculated descriptors:")
descriptor_cols = ['MolWt', 'LogP', 'TPSA', 'HBD', 'HBA', 'NumRings']
print(df_with_desc[['Name'] + descriptor_cols])

print("\nℹ These 11 descriptors are optimized for quick EDA and chemical space visualization")

# ============================================================================
# Example 2: Detect Categorical Columns Automatically
# ============================================================================
print("\n\n2. DETECT CATEGORICAL COLUMNS")
print("-" * 70)

from pharmatoxai import detect_categorical_columns

# Sample dataset with mixed types
df_mixed = pd.DataFrame({
    'SMILES': ['CCO', 'CCN', 'CCC', 'CCCl'],
    'Activity': [0, 1, 0, 1],          # Binary - should be categorical
    'Class': ['A', 'B', 'A', 'C'],     # String - categorical
    'LogP': [1.2, 2.3, 3.1, 1.8],      # Continuous - not categorical
    'Count': [5, 7, 5, 8],              # Low cardinality - categorical
})

print("Dataset columns:")
print(df_mixed.dtypes)

categorical = detect_categorical_columns(df_mixed, threshold=10)
continuous = [c for c in df_mixed.columns if c not in categorical]

print(f"\nCategorical columns (detected): {categorical}")
print(f"Continuous columns: {continuous}")

# ============================================================================
# Example 3: Diagnose Class Imbalance
# ============================================================================
print("\n\n3. DIAGNOSE CLASS IMBALANCE")
print("-" * 70)

from pharmatoxai import diagnose_class_imbalance

# Create imbalanced dataset
df_imbalanced = pd.DataFrame({
    'SMILES': ['CCO'] * 85 + ['CCN'] * 15,
    'Activity': [0] * 85 + [1] * 15  # 85:15 imbalance (5.67:1 ratio)
})

diagnosis = diagnose_class_imbalance(df_imbalanced, 'Activity')

print("Class distribution:")
print(diagnosis['class_counts'])

print(f"\nImbalance metrics:")
print(f"  Imbalance ratio: {diagnosis['imbalance_ratio']:.2f}")
print(f"  Effective # classes: {diagnosis['effective_n_classes']:.2f}")
print(f"  Severe imbalance: {diagnosis['is_severe']}")

print(f"\nRecommendations:")
for rec in diagnosis['recommendations']:
    print(f"  • {rec}")

# ============================================================================
# Example 4: Quick Chemical Space EDA
# ============================================================================
print("\n\n4. QUICK CHEMICAL SPACE EDA")
print("-" * 70)

from pharmatoxai import quick_chemical_space_eda
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend

# Sample dataset with diverse molecules
df_space = pd.DataFrame({
    'SMILES': [
        'CCO', 'CCCO', 'CCCCO',           # Alcohols
        'c1ccccc1', 'c1ccccc1C', 'c1ccccc1CC',  # Aromatics
        'CC(=O)O', 'CCC(=O)O',            # Carboxylic acids
        'CCN', 'CCCN',                     # Amines
    ],
    'Activity': [1, 1, 1, 0, 0, 0, 1, 1, 0, 0]
})

print(f"Analyzing chemical space for {len(df_space)} molecules...")

# Perform rapid EDA
result = quick_chemical_space_eda(
    df_space,
    smiles_col='SMILES',
    target_col='Activity',
    method='pca',
    random_state=42
)

print(f"\n✓ Calculated 11 basic descriptors")
print(f"✓ Generated 2D PCA embedding: {result['embedding'].shape}")
print(f"✓ Computed correlation matrix: {result['correlation_matrix'].shape}")
print(f"✓ Created chemical space plot")

print("\nTop correlations between descriptors:")
corr = result['correlation_matrix']
# Get upper triangle (avoid duplicates)
mask = np.triu(np.ones(corr.shape), k=1).astype(bool)
correlations = corr.where(mask).stack().sort_values(ascending=False)
for (desc1, desc2), corr_val in list(correlations.head(3).items()):
    print(f"  {desc1} ↔ {desc2}: {corr_val:.3f}")

# ============================================================================
# Example 5: CAS to SMILES Conversion
# ============================================================================
print("\n\n5. CAS TO SMILES CONVERSION")
print("-" * 70)

from pharmatoxai import cas_to_smiles

print("Note: This function requires:")
print("  1. cirpy package (pip install cirpy)")
print("  2. Internet connection to query NIH CACTUS")

print("\nExample usage:")
print("  >>> smiles = cas_to_smiles('50-00-0')  # Formaldehyde")
print("  >>> print(smiles)")
print("  'C=O'")

print("\n  >>> df['SMILES'] = df['CAS'].apply(cas_to_smiles)")
print("  >>> df = df.dropna(subset=['SMILES'])")

# ============================================================================
# Example 6: TDC Dataset Loading
# ============================================================================
print("\n\n6. THERAPEUTICS DATA COMMONS (TDC) INTEGRATION")
print("-" * 70)

from pharmatoxai import load_tdc_dataset, list_tdc_datasets

print("Note: These functions require:")
print("  1. PyTDC package (pip install PyTDC)")
print("  2. Internet connection to download datasets")

print("\nExample usage:")
print("  # Load Caco-2 permeability dataset")
print("  >>> df = load_tdc_dataset('Caco2_Wang', task_type='ADME')")
print("  >>> df = df.rename(columns={'Drug': 'SMILES', 'Y': 'Caco2'})")
print("  >>> print(len(df))")
print("  906")

print("\n  # List available datasets")
print("  >>> datasets = list_tdc_datasets(task_type='ADME')")
print("  >>> print(datasets['ADME'][:5])")
print("  ['Caco2_Wang', 'Lipophilicity_AstraZeneca', ...]")

print("\nPopular TDC datasets:")
print("  ADME: Caco2_Wang, Lipophilicity_AstraZeneca, Solubility_AqSolDB")
print("  Tox:  hERG, AMES, DILI, LD50_Zhu")
print("  Full catalog: https://tdcommons.ai/")

# ============================================================================
# Summary
# ============================================================================
print("\n\n" + "=" * 70)
print("SUMMARY")
print("=" * 70)

print("\nNew capabilities added:")
print("  ✓ Lightweight descriptor calculation for rapid EDA")
print("  ✓ Automatic variable type detection")
print("  ✓ Class imbalance diagnosis with recommendations")
print("  ✓ Integrated chemical space visualization workflow")
print("  ✓ CAS number to SMILES conversion")
print("  ✓ Therapeutics Data Commons integration")

print("\nAll functions are:")
print("  • Non-disruptive (additive only)")
print("  • Backward compatible")
print("  • Well-documented")
print("  • Consistent with existing APIs")

print("\nFor more information, see:")
print("  • COMPARISON_FIRST_CODE_IDEA.md")
print("  • RESUMEN_COMPARACION.md")

print("\n" + "=" * 70)
print("✓ Demonstration complete!")
print("=" * 70)
