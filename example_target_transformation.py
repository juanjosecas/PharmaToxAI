"""
Example script demonstrating target transformation analysis.

This script shows how to use the new target transformation utilities
to analyze and select the best transformation for continuous variables.
"""

import numpy as np
import pandas as pd
import sys
import os

# Add src to path for development
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from pharmatoxai.eda import (
    analyze_target_transformations,
    plot_target_transformations,
    recommend_and_transform_target
)

def main():
    print("="*70)
    print("Target Transformation Analysis - Example")
    print("="*70)
    
    # Create synthetic skewed data (similar to toxicity data)
    np.random.seed(42)
    
    # Simulate different types of target distributions
    examples = {
        "Exponential (right-skewed)": np.random.exponential(2, 200),
        "Log-normal (highly skewed)": np.random.lognormal(0, 1, 200),
        "Normal (baseline)": np.random.normal(5, 2, 200),
        "Uniform (no skew)": np.random.uniform(0, 10, 200),
    }
    
    for name, data in examples.items():
        print(f"\n{'-'*70}")
        print(f"Example: {name}")
        print(f"{'-'*70}")
        
        y = pd.Series(data, name=name)
        
        # Analyze transformations
        print(f"\nOriginal distribution:")
        print(f"  Mean: {y.mean():.3f}")
        print(f"  Std:  {y.std():.3f}")
        print(f"  Skew: {y.skew():.3f}")
        print(f"  Kurt: {y.kurtosis():.3f}")
        
        # Get transformation recommendation
        transformer, y_transformed, results = recommend_and_transform_target(
            y, 
            verbose=False
        )
        
        print(f"\nRecommended transformation: {results['recommendation']}")
        print(f"Transformer type: {type(transformer).__name__}")
        
        # Show top 3 transformations
        print(f"\nTop 3 transformations (normality score - lower is better):")
        top_3 = results['scores'].head(3)
        for idx, (trans_name, row) in enumerate(top_3.iterrows(), 1):
            print(f"  {idx}. {trans_name:20s} - score: {row['normality_score']:.4f} "
                  f"(skew: {row['skewness']:6.3f}, kurt: {row['kurtosis']:6.3f})")
        
        # Show transformed statistics
        print(f"\nTransformed distribution:")
        print(f"  Mean: {y_transformed.mean():.3f}")
        print(f"  Std:  {y_transformed.std():.3f}")
        print(f"  Skew: {pd.Series(y_transformed).skew():.3f}")
        print(f"  Kurt: {pd.Series(y_transformed).kurtosis():.3f}")
    
    print(f"\n{'='*70}")
    print("Example completed successfully!")
    print(f"{'='*70}")
    print("\nNote: To visualize transformations, use plot_target_transformations()")
    print("      This will show histograms comparing all transformation options.")

if __name__ == "__main__":
    main()
