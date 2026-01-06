"""
Example demonstrating the classification label encoding fix.

This script shows how the classification modules now handle label encoding
transparently, eliminating the need for manual label transformation.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import pandas as pd
import numpy as np
from pharmatoxai.training_classification import train_classification_model
from pharmatoxai.evaluation_classification import evaluate_classification_model

def main():
    print("="*70)
    print("Classification Label Encoding Fix - Demonstration")
    print("="*70)
    
    # Create sample data with string labels (common in drug discovery)
    np.random.seed(42)
    X_train = pd.DataFrame(np.random.rand(150, 20), 
                          columns=[f'Descriptor_{i}' for i in range(20)])
    y_train = pd.Series(['Toxic', 'Non-Toxic'] * 75, name='Toxicity')
    
    X_test = pd.DataFrame(np.random.rand(50, 20),
                         columns=[f'Descriptor_{i}' for i in range(20)])
    y_test = pd.Series(['Toxic', 'Non-Toxic'] * 25, name='Toxicity')
    
    print("\n📊 Training Data:")
    print(f"  Features: {X_train.shape}")
    print(f"  Target classes: {y_train.unique()}")
    print(f"  Target type: {y_train.dtype}")
    
    # BEFORE: Users had to manually encode labels
    print("\n" + "="*70)
    print("❌ OLD APPROACH (Manual Encoding Required)")
    print("="*70)
    print("""
# Train model
model = train_classification_model(X_train, y_train)

# PROBLEM: Had to manually encode test labels
if hasattr(model, "label_encoder"):
    y_test_encoded = model.label_encoder.transform(y_test.values)
else:
    y_test_encoded = y_test.values

# Evaluate with encoded labels
metrics = evaluate_classification_model(model, X_test, y_test_encoded)

# PROBLEM: Predictions returned encoded integers, not original labels
predictions = model.predict(X_test)  # Returns: [0, 1, 0, 1, ...]
    """)
    
    # AFTER: Automatic label handling
    print("\n" + "="*70)
    print("✅ NEW APPROACH (Automatic Encoding)")
    print("="*70)
    
    # Train model
    print("\n1. Train model (label encoding handled internally):")
    model = train_classification_model(X_train, y_train, 
                                      model_type='xgboost', 
                                      tune=False)
    print(f"   ✓ Model trained: {type(model).__name__}")
    print(f"   ✓ Original classes preserved: {model.classes_}")
    
    # Make predictions - returns original labels!
    print("\n2. Make predictions (returns original labels):")
    predictions = model.predict(X_test[:10])
    print(f"   ✓ Predictions: {predictions}")
    print(f"   ✓ Type: {type(predictions[0])} (strings, not integers!)")
    
    # Evaluate - works with original labels!
    print("\n3. Evaluate model (no manual encoding needed):")
    metrics = evaluate_classification_model(model, X_test, y_test)
    print(f"   ✓ Accuracy: {metrics['Accuracy']:.4f}")
    print(f"   ✓ Precision: {metrics['Precision']:.4f}")
    print(f"   ✓ Recall: {metrics['Recall']:.4f}")
    print(f"   ✓ F1-Score: {metrics['F1']:.4f}")
    print(f"   ✓ ROC-AUC: {metrics.get('ROC_AUC', 'N/A'):.4f}")
    
    # Advanced: Can still access encoded predictions if needed
    print("\n4. Advanced: Access encoded predictions when needed:")
    predictions_encoded = model.predict_encoded(X_test[:5])
    print(f"   ✓ Encoded predictions: {predictions_encoded}")
    print(f"   ✓ Can transform back: {model.inverse_transform_labels(predictions_encoded)}")
    
    print("\n" + "="*70)
    print("✅ Benefits of the Fix:")
    print("="*70)
    print("""
1. ✓ No manual label encoding required
2. ✓ Predictions return original labels (intuitive)
3. ✓ Evaluation works with original labels
4. ✓ Consistent behavior across all functions
5. ✓ Works with strings, integers, and categorical labels
6. ✓ Backward compatible with existing code
7. ✓ Less error-prone for users
    """)
    
    print("\n" + "="*70)
    print("Example completed successfully!")
    print("="*70)

if __name__ == "__main__":
    main()
