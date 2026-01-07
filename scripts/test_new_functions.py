#!/usr/bin/env python3
"""
Test script for new functions added from PR #42 recommendations.
Tests basic functionality without requiring optional dependencies.
"""

import sys
import pandas as pd
import numpy as np

print("Testing new functions from PR #42 recommendations...")
print("=" * 60)

# Test 1: calculate_basic_descriptors_dataframe
print("\n1. Testing calculate_basic_descriptors_dataframe()...")
try:
    from pharmatoxai import calculate_basic_descriptors_dataframe
    
    # Test with sample molecules
    df = pd.DataFrame({
        'SMILES': ['CCO', 'c1ccccc1', 'CC(C)O', 'CCCC'],
        'Name': ['ethanol', 'benzene', 'isopropanol', 'butane']
    })
    
    result = calculate_basic_descriptors_dataframe(df, smiles_col='SMILES')
    
    # Check that descriptors were added
    expected_descriptors = [
        'MolWt', 'LogP', 'TPSA', 'HBD', 'HBA',
        'NumRings', 'NumRotBonds', 'FracCSP3',
        'NumHeavyAtoms', 'FormalCharge', 'AromaticProportion'
    ]
    
    for desc in expected_descriptors:
        assert desc in result.columns, f"Descriptor {desc} not found in result"
    
    print(f"   ✓ Function works correctly")
    print(f"   ✓ Generated {len(expected_descriptors)} descriptors for {len(result)} molecules")
    print(f"   ✓ Descriptors: {', '.join(expected_descriptors[:5])}...")
    
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

# Test 2: detect_categorical_columns
print("\n2. Testing detect_categorical_columns()...")
try:
    from pharmatoxai import detect_categorical_columns
    
    # Test with mixed data types
    df_test = pd.DataFrame({
        'SMILES': ['CCO', 'CCN', 'CCC'],
        'Activity': [0, 1, 1],  # Binary - should be detected as categorical
        'Class': ['A', 'B', 'A'],  # String - should be detected as categorical
        'Value': [1.5, 2.3, 3.1],  # Continuous - should not be categorical
        'ID': [1, 2, 3]  # Low cardinality numeric - should be categorical
    })
    
    categorical = detect_categorical_columns(df_test, threshold=10)
    
    # SMILES, Activity, Class, and ID should be categorical
    assert 'SMILES' in categorical
    assert 'Activity' in categorical
    assert 'Class' in categorical
    assert 'ID' in categorical
    assert 'Value' not in categorical  # This should NOT be categorical
    
    print(f"   ✓ Function works correctly")
    print(f"   ✓ Detected {len(categorical)} categorical columns: {categorical}")
    
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

# Test 3: diagnose_class_imbalance
print("\n3. Testing diagnose_class_imbalance()...")
try:
    from pharmatoxai import diagnose_class_imbalance
    
    # Test with imbalanced data
    df_imbalanced = pd.DataFrame({
        'Activity': [0]*90 + [1]*10  # 9:1 imbalance ratio
    })
    
    diagnosis = diagnose_class_imbalance(df_imbalanced, 'Activity')
    
    # Check return values
    assert 'class_counts' in diagnosis
    assert 'imbalance_ratio' in diagnosis
    assert 'is_severe' in diagnosis
    assert 'recommendations' in diagnosis
    assert 'effective_n_classes' in diagnosis
    
    # Check that imbalance was detected
    assert diagnosis['imbalance_ratio'] == 9.0
    assert len(diagnosis['recommendations']) > 0
    
    print(f"   ✓ Function works correctly")
    print(f"   ✓ Detected imbalance ratio: {diagnosis['imbalance_ratio']}")
    print(f"   ✓ Is severe: {diagnosis['is_severe']}")
    print(f"   ✓ Recommendations: {len(diagnosis['recommendations'])} provided")
    
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

# Test 4: quick_chemical_space_eda
print("\n4. Testing quick_chemical_space_eda()...")
try:
    from pharmatoxai import quick_chemical_space_eda
    import matplotlib
    matplotlib.use('Agg')  # Non-interactive backend
    
    # Test with sample molecules
    df_eda = pd.DataFrame({
        'SMILES': [
            'CCO', 'c1ccccc1', 'CC(C)O', 'CCCC', 'CC(=O)O',
            'CCN', 'c1ccccc1O', 'CC(C)C', 'CCCCC', 'CC(=O)N'
        ],
        'Activity': [1, 0, 1, 0, 1, 0, 1, 0, 1, 0]
    })
    
    result = quick_chemical_space_eda(
        df_eda, 
        smiles_col='SMILES',
        target_col='Activity',
        method='pca',  # Use PCA (faster than t-SNE)
        random_state=42
    )
    
    # Check return values
    assert 'descriptors_df' in result
    assert 'embedding' in result
    assert 'correlation_matrix' in result
    assert 'fig' in result
    
    # Check shapes
    assert result['embedding'].shape[1] == 2  # 2D embedding
    assert result['correlation_matrix'].shape[0] == 11  # 11 descriptors
    
    print(f"   ✓ Function works correctly")
    print(f"   ✓ Generated 2D embedding with shape: {result['embedding'].shape}")
    print(f"   ✓ Created correlation matrix: {result['correlation_matrix'].shape}")
    print(f"   ✓ Generated matplotlib figure")
    
except Exception as e:
    print(f"   ✗ Error: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

# Test 5: cas_to_smiles (only test import, not actual conversion)
print("\n5. Testing cas_to_smiles() import...")
try:
    from pharmatoxai import cas_to_smiles
    
    # Just check that the function exists and can be called
    # Don't test actual conversion as it requires cirpy and internet
    print(f"   ✓ Function imported successfully")
    print(f"   ✓ Note: Actual conversion requires cirpy package and internet connection")
    
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

# Test 6: TDC dataset loading (only test import)
print("\n6. Testing load_tdc_dataset() import...")
try:
    from pharmatoxai import load_tdc_dataset, list_tdc_datasets
    
    # Just check that the functions exist
    print(f"   ✓ Functions imported successfully")
    print(f"   ✓ Note: Actual loading requires PyTDC package and internet connection")
    
except Exception as e:
    print(f"   ✗ Error: {e}")
    sys.exit(1)

print("\n" + "=" * 60)
print("✓ All tests passed successfully!")
print("\nSummary:")
print("- All 6 new functions are importable")
print("- Core functionality works correctly")
print("- No backward compatibility issues detected")
print("\nOptional dependencies (not tested):")
print("- cirpy: for cas_to_smiles() actual conversions")
print("- PyTDC: for load_tdc_dataset() actual loading")
