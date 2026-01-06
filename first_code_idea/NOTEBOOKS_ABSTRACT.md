# PharmaToxAI First Code Idea - Notebooks Abstract

## Overview
This document provides a comprehensive overview of the functionality and capabilities of the Jupyter notebooks contained in the `first_code_idea` folder. These notebooks represent the initial development and prototyping phase of the PharmaToxAI QSAR/QSPR/ADMET modeling framework.

---

## Notebooks Summary

### 0_DataRetrieving.ipynb
**Purpose:** Data acquisition and dataset preparation from external sources

**Functionality:**
- **TDC Integration:** Uses the Therapeutics Data Commons (PyTDC) library to access ML-ready datasets
  - Demonstrates data loading from ADME endpoints (e.g., Caco2 permeability)
  - Shows integration with TDC's standardized ML tasks
- **UCI ML Repository:** Accesses datasets from the UC Irvine Machine Learning Repository
  - Example: Risk factors for chronic kidney disease dataset
  - Includes metadata retrieval and dataset exploration
- **Data Formats:** Handles multiple data formats (CSV, Excel, JSON, Parquet)
- **Data Export:** Saves datasets locally for subsequent processing

**Key Capabilities:**
- Automated dataset downloading from curated sources
- Dataset metadata inspection
- Initial data quality checks
- Support for both ADME/QSAR and general biomedical datasets

---

### 1a_EDA-continua.ipynb
**Purpose:** Exploratory Data Analysis for continuous (regression) targets

**Functionality:**
- **Data Loading:** Universal data loader supporting multiple file formats (CSV, Excel, JSON, Parquet, TSV)
- **Molecular Validation:** SMILES string validation using RDKit
  - Invalid molecule detection and filtering
  - Molecule standardization capabilities
- **Descriptor Calculation:** 
  - Basic physicochemical descriptors (MolWt, LogP, TPSA, HBA/HBD)
  - Structural descriptors (NumRings, RotatableBonds, AromaticProportion)
  - Molecular complexity metrics (FracCSP3, NumHeavyAtoms)
- **Statistical Analysis:**
  - Distribution analysis of continuous targets
  - Outlier detection and handling
  - Correlation analysis between descriptors and target
- **Visualizations:**
  - Target distribution histograms
  - Descriptor boxplots and violin plots
  - Correlation heatmaps
  - Pairwise scatter plots (pairplot) with target coloring
  - t-SNE dimensionality reduction for chemical space visualization

**Key Capabilities:**
- Comprehensive statistical profiling of continuous QSAR/QSPR datasets
- Chemical space exploration
- Feature-target relationship analysis
- Publication-ready visualizations
- Handles missing data and outliers

---

### 1b_EDA-categorica.ipynb
**Purpose:** Exploratory Data Analysis for categorical (classification) targets

**Functionality:**
- **Data Loading:** Same universal loader as 1a
- **Molecular Validation:** SMILES validation and standardization
- **Descriptor Calculation:** Same descriptor suite as 1a
- **Class Distribution Analysis:**
  - Frequency tables and proportions
  - Class imbalance detection
  - Effective number of classes calculation
  - Imbalance ratio metrics
- **Statistical Analysis:**
  - Descriptor distributions per class
  - Inter-class comparison statistics
  - Chi-square tests for categorical relationships
- **Visualizations:**
  - Class distribution bar plots
  - Descriptor distributions by class (boxplots, violin plots)
  - t-SNE with categorical coloring
  - Cluster visualization (if clustering applied)
- **Imbalance Strategy Recommendations:**
  - Automatic detection of severe imbalance
  - Suggestions for SMOTE, resampling, or class weighting

**Key Capabilities:**
- Comprehensive classification dataset analysis
- Imbalance diagnosis and remediation strategies
- Class-wise descriptor profiling
- Chemical space visualization colored by activity class
- Supports multi-class classification scenarios

---

### 2a_Molecular_Descriptors.ipynb
**Purpose:** Generation of molecular fingerprints and descriptors

**Functionality:**
- **Morgan Fingerprints:**
  - Count-based fingerprints (MorganFP_count)
  - Binary fingerprints (MorganFP_binary)
  - Configurable radius and bit length
- **SMILES Processing:**
  - Canonical SMILES generation
  - Stereochemistry preservation
  - Salt stripping and neutralization
- **Descriptor Types:**
  - 2D molecular fingerprints
  - Physicochemical properties
  - Topological descriptors
- **Data Export:**
  - Saves descriptor matrices in Parquet format
  - Maintains SMILES-descriptor alignment
  - Preserves target variable

**Key Capabilities:**
- High-throughput fingerprint generation
- Multiple fingerprint types for algorithm comparison
- Memory-efficient processing
- RDKit integration for molecular representation
- Reproducible descriptor generation

---

### 3a_Clean_descriptors_continua.ipynb
**Purpose:** Data cleaning and preprocessing for continuous target models

**Functionality:**
- **Missing Value Handling:**
  - Detection of missing values across features
  - Imputation strategies (median, mean)
- **Variance Filtering:**
  - Low-variance feature removal
  - Near-zero variance detection
- **Correlation Analysis:**
  - High correlation feature removal (multicollinearity)
  - Configurable correlation threshold
- **Outlier Detection:**
  - Statistical outlier identification
  - Optional outlier removal or capping
- **Feature Scaling:**
  - StandardScaler for continuous features
  - Preservation of binary features (0/1)
  - Separate treatment of fingerprint vs descriptor features
- **Data Splitting:**
  - Train-test split with stratification on binned target
  - Ensures representative distributions in both sets
- **Quality Control:**
  - Pre/post cleaning statistics
  - Feature reduction summary
  - Data integrity checks

**Key Capabilities:**
- Automated feature cleaning pipeline
- Multicollinearity removal
- Outlier handling
- Proper train-test split with no data leakage
- Saves cleaned datasets for modeling

---

### 3b_Clean_descriptors_category.ipynb
**Purpose:** Data cleaning and preprocessing for categorical target models

**Functionality:**
- **Missing Value Handling:** Same as 3a
- **Variance Filtering:** Adapted for classification
- **Correlation Analysis:** Same multicollinearity removal
- **Class Balance Assessment:**
  - Automatic imbalance detection
  - Recommendations for resampling
- **Feature Scaling:** Same as 3a
- **Data Splitting:**
  - **Stratified split** to maintain class proportions
  - Critical for imbalanced datasets
- **Quality Control:** Same as 3a

**Key Capabilities:**
- Classification-specific preprocessing
- Stratified splitting for fair evaluation
- Class imbalance handling
- Feature selection for classification
- Saves cleaned datasets with proper stratification

---

### 4a_TrainingVal_Regresion.ipynb
**Purpose:** Model training and validation for regression tasks

**Functionality:**
- **Data Loading:**
  - Loads cleaned descriptors and targets
  - Handles train-test alignment
  - Optional scaling with StandardScaler
- **Model Training:**
  - Gradient Boosting Regressor (primary)
  - Configurable hyperparameters
  - Support for other regressors (extensible)
- **Cross-Validation:**
  - Repeated K-Fold CV (10-fold, 5 repeats recommended)
  - Multiple metrics: R², MAE, RMSE
  - Statistical stability assessment
- **Model Evaluation:**
  - Automatic model quality diagnosis
  - Comparison against baseline metrics (MAD, range)
  - Performance threshold checks
- **Feature Importance:**
  - Gradient Boosting feature importance plots
  - Normalized importance scores
  - Top feature identification
- **Visualizations:**
  - CV results per fold (bar plots)
  - Feature importance bar plots
  - Predicted vs actual plots (if included)

**Key Capabilities:**
- Robust regression modeling with CV
- Multiple performance metrics
- Automatic model diagnostics
- Feature importance analysis
- Publication-ready performance plots
- Saves trained models and scalers

---

### 4b_TrainingVal-Clasificacion.ipynb
**Purpose:** Model training and validation for classification tasks

**Functionality:**
- **Data Loading:** Same as 4a with categorical targets
- **Model Training:**
  - Gradient Boosting Classifier
  - XGBoost, LightGBM support
  - Class weighting for imbalance
- **Cross-Validation:**
  - Stratified CV to preserve class ratios
  - Multiple metrics: Accuracy, Balanced Accuracy, F1, Precision, Recall, MCC
- **Model Evaluation:**
  - Confusion matrix analysis
  - Per-class performance metrics
  - ROC curves and AUC (binary/multiclass)
  - Precision-Recall curves
- **Class Imbalance Handling:**
  - Automatic class weight adjustment
  - SMOTE integration (if needed)
  - Evaluation focused on minority class
- **Feature Importance:** Same as 4a
- **Visualizations:**
  - Confusion matrices (heatmap)
  - ROC curves
  - PR curves
  - Feature importance plots

**Key Capabilities:**
- Classification with imbalance handling
- Multi-metric evaluation
- Class-wise performance analysis
- Advanced visualizations (ROC, PR, confusion matrix)
- Saves trained classifiers

---

### 5_GNN Clasificacion.ipynb
**Purpose:** Graph Neural Network (GNN) for molecular classification

**Functionality:**
- **Graph Representation:**
  - Molecular graphs from SMILES
  - Node features (atom types, properties)
  - Edge features (bond types)
- **GNN Architecture:**
  - Graph Convolutional Networks (GCN) or similar
  - Message passing layers
  - Graph pooling for molecule-level predictions
- **Deep Learning Setup:**
  - PyTorch or DGL backend
  - Custom training loops
  - GPU acceleration support
- **Training:**
  - Mini-batch training
  - Learning rate scheduling
  - Early stopping
- **Evaluation:**
  - Classification metrics
  - Comparison with fingerprint-based models

**Key Capabilities:**
- End-to-end learning from molecular graphs
- No need for manual featurization
- State-of-the-art deep learning for QSAR
- GPU-accelerated training
- Graph-based molecular representation

---

### 5_Red Neuronal Clasificacion.ipynb
**Purpose:** Feed-Forward Neural Network for classification

**Functionality:**
- **Architecture:**
  - Dense (fully connected) layers
  - Dropout for regularization
  - BatchNormalization
- **Input:**
  - Molecular fingerprints or descriptors
  - Standardized features
- **Training:**
  - Adam or SGD optimizer
  - Cross-entropy loss
  - Mini-batch gradient descent
  - Early stopping and model checkpointing
- **Hyperparameter Tuning:**
  - Grid search or random search
  - Number of layers, neurons, dropout rate
- **Evaluation:**
  - Same classification metrics as 4b
  - Learning curves (loss, accuracy over epochs)

**Key Capabilities:**
- Deep learning on molecular fingerprints
- Flexible architecture design
- Regularization techniques
- Hyperparameter optimization
- Comparison with traditional ML

---

### 5b_Regresion_Redneuronal.ipynb
**Purpose:** Feed-Forward Neural Network for regression

**Functionality:**
- **Architecture:**
  - Dense layers
  - Dropout and BatchNormalization
- **Input:**
  - Molecular fingerprints or descriptors
- **Training:**
  - MSE or MAE loss
  - Adam optimizer
  - Early stopping
- **Hyperparameter Tuning:**
  - Learning rate, batch size, architecture
- **Evaluation:**
  - R², MAE, RMSE
  - Learning curves

**Key Capabilities:**
- Deep learning for QSAR regression
- Comparison with Gradient Boosting
- Flexible model design
- Early stopping to prevent overfitting

---

### TherapeuticsDataCommons.ipynb
**Purpose:** Extended tutorial on using TDC for ADMET modeling

**Functionality:**
- **TDC Overview:**
  - Dataset catalog exploration
  - Task types (single/multi-instance prediction, generation)
- **Data Access:**
  - Simplified API for dataset loading
  - Automatic train-val-test splits
- **Benchmarking:**
  - Access to curated leaderboards
  - Standardized evaluation protocols
- **Integration:**
  - Shows how TDC fits into PharmaToxAI workflow

**Key Capabilities:**
- Streamlined access to ADMET datasets
- Reproducible benchmarking
- Community-standard evaluation
- Integration example for PharmaToxAI

---

## Common Patterns and Capabilities Across Notebooks

### Data Handling
- **Formats:** CSV, Excel, Parquet, JSON, TSV
- **SMILES Validation:** RDKit-based molecular validation
- **Missing Data:** Multiple imputation strategies
- **Outliers:** Detection and handling options

### Molecular Descriptors
- **Fingerprints:** Morgan (count/binary), MACCS (if used)
- **Physicochemical:** MolWt, LogP, TPSA, HBA/HBD, etc.
- **Structural:** Rings, rotatable bonds, aromatic rings
- **RDKit Integration:** Canonical SMILES, neutralization, salt removal

### Preprocessing
- **Feature Cleaning:** Variance filtering, correlation removal
- **Scaling:** StandardScaler, preservation of binary features
- **Splitting:** Stratified, scaffold-based (if used), random
- **Sanitization:** NaN/Inf handling, clipping

### Modeling
- **Regression:** Gradient Boosting, Neural Networks
- **Classification:** Gradient Boosting, Neural Networks, GNNs
- **Cross-Validation:** Repeated K-Fold, Stratified
- **Metrics:** 
  - Regression: R², MAE, RMSE
  - Classification: Accuracy, Balanced Accuracy, F1, MCC, ROC-AUC

### Visualization
- **EDA:** Distributions, boxplots, violin plots, pairplots, t-SNE
- **Model Performance:** CV bar plots, confusion matrices, ROC curves, PR curves
- **Feature Importance:** Bar plots with normalized scores
- **Chemical Space:** t-SNE with coloring by target/class

### Reproducibility
- **Random Seeds:** Set across numpy, sklearn, torch
- **Versioning:** Python, pandas, RDKit, scikit-learn versions noted
- **Saved Artifacts:** Models, scalers, cleaned datasets in Parquet

---

## Workflow Summary

The notebooks collectively form a complete QSAR/QSPR modeling pipeline:

1. **Data Retrieval (0):** Download datasets from TDC, UCI, or custom sources
2. **EDA (1a/1b):** Explore data, validate molecules, calculate descriptors, visualize chemical space
3. **Descriptor Generation (2a):** Generate Morgan fingerprints and other molecular representations
4. **Preprocessing (3a/3b):** Clean features, handle missing values, remove multicollinearity, split data
5. **Modeling (4a/4b, 5, 5b):** Train and validate models (Gradient Boosting, Neural Networks, GNNs)
6. **Evaluation:** Multi-metric evaluation, feature importance, visualizations

---

## Technical Stack

- **Python:** 3.10+
- **Core Libraries:**
  - `pandas` (2.1+): Data manipulation
  - `numpy` (1.26+): Numerical operations
  - `scikit-learn` (1.5+): ML algorithms, preprocessing, metrics
  - `RDKit` (2023.9+): Cheminformatics, fingerprints, descriptors
- **Visualization:**
  - `matplotlib` (3.7+)
  - `seaborn` (0.13+)
- **Deep Learning:**
  - `torch` (PyTorch): Neural networks
  - `dgl` or `torch_geometric`: GNNs (if used)
- **ADMET Data:**
  - `PyTDC`: Therapeutics Data Commons
- **Model Persistence:**
  - `joblib`: Save/load models and scalers

---

## Key Strengths

1. **Comprehensive EDA:** Both regression and classification pipelines with extensive visualization
2. **Chemical Validity:** SMILES validation and standardization at every step
3. **Robust Preprocessing:** Automated cleaning, multicollinearity removal, stratified splitting
4. **Multiple Modeling Approaches:** Traditional ML (Gradient Boosting) and Deep Learning (NN, GNN)
5. **Rigorous Evaluation:** Cross-validation, multiple metrics, class imbalance handling
6. **Reproducibility:** Random seeds, versioning, saved artifacts
7. **Visualization:** Publication-ready plots for EDA, performance, and interpretability
8. **Flexibility:** Supports both regression and classification, multiple descriptor types
9. **Integration:** Connects with standard ADMET data sources (TDC)

---

## Areas for Improvement (Based on PharmaToxAI Project Goals)

1. **Modularization:** Convert notebook code into reusable functions/modules (align with `src/pharmatoxai/`)
2. **Scaffold Splitting:** Add scaffold-based splitting to avoid data leakage
3. **Applicability Domain:** Add AD analysis for model reliability
4. **Alerts:** Integrate structural alerts (PAINS, Brenk, etc.)
5. **Standardization:** Use consistent APIs across notebooks (align with `data_io.py`, `curation.py`, etc.)
6. **Testing:** Add unit tests for critical functions
7. **Documentation:** Convert notebook insights into docstrings and READMEs

---

## Conclusion

The `first_code_idea` notebooks represent a solid foundation for a QSAR/QSPR/ADMET modeling framework. They demonstrate:
- Complete data-to-model pipelines for both regression and classification
- Rigorous statistical and chemical validation
- Multiple modeling paradigms (traditional ML and deep learning)
- Extensive visualization and interpretability

These notebooks serve as prototypes and proof-of-concept implementations that can be refactored into the production-ready `PharmaToxAI` library structure.

---

**Document Created:** 2026-01-06  
**Author:** PharmaToxAI Development Team  
**Version:** 1.0
