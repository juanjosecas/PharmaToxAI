# First Code Idea - Refactored Notebooks

This directory contains the initial prototype notebooks for the PharmaToxAI QSAR/QSPR/ADMET modeling framework.

## Directory Contents

### Notebooks (Execution Order)

1. **0_DataRetrieving.ipynb** - Data acquisition from external sources (TDC, UCI ML Repository)
2. **1a_EDA-continua.ipynb** - Exploratory Data Analysis for continuous/regression targets
3. **1b_EDA-categorica.ipynb** - Exploratory Data Analysis for categorical/classification targets
4. **2a_Molecular_Descriptors.ipynb** - Generation of molecular fingerprints and descriptors
5. **3a_Clean_descriptors_continua.ipynb** - Data cleaning and preprocessing for regression
6. **3b_Clean_descriptors_category.ipynb** - Data cleaning and preprocessing for classification
7. **4a_TrainingVal_Regresion.ipynb** - Model training and validation for regression
8. **4b_TrainingVal-Clasificacion.ipynb** - Model training and validation for classification
9. **5_GNN Clasificacion.ipynb** - Graph Neural Network for molecular classification
10. **5_Red Neuronal Clasificacion.ipynb** - Feed-Forward Neural Network for classification
11. **5b_Regresion_Redneuronal.ipynb** - Feed-Forward Neural Network for regression
12. **TherapeuticsDataCommons.ipynb** - Tutorial on using TDC for ADMET modeling

### Shared Utilities

**notebook_utils.py** - Consolidated utility functions used across multiple notebooks:
- Data I/O functions (`load_dataset`, `save_dataframe`, `read_data`)
- Molecular chemistry functions (`cas_to_smiles`, `estandarizar_smiles`)
- RDKit descriptor calculation (`calc_basic_rdkit_descriptors`)
- Helper functions for molecular operations

### Documentation

- **NOTEBOOKS_ABSTRACT.md** - Detailed description of each notebook's functionality
- **REFACTORING_SUMMARY.md** - Summary of refactoring work to eliminate code redundancy

## Using the Notebooks

### Prerequisites

Ensure all dependencies are installed:
```bash
pip install -r ../requirements.txt
```

### Importing Shared Utilities

All notebooks now import common functions from `notebook_utils.py`:

```python
from notebook_utils import (
    load_dataset,
    save_dataframe,
    cas_to_smiles,
    estandarizar_smiles,
    calc_basic_rdkit_descriptors,
    DESCRIPTOR_NAMES
)
```

### Workflow

The typical workflow follows this pattern:

1. **Data Retrieval** (Notebook 0) → Download and prepare datasets
2. **Exploratory Analysis** (Notebooks 1a/1b) → Understand data distribution and chemical space
3. **Feature Generation** (Notebook 2a) → Generate molecular fingerprints
4. **Data Cleaning** (Notebooks 3a/3b) → Remove redundant features, handle missing values
5. **Model Training** (Notebooks 4a/4b, 5, 5b) → Train and evaluate ML/DL models

## Refactoring Benefits

The notebooks have been refactored to:
- **Eliminate ~440 lines** of duplicate code
- **Consolidate 10 common functions** into a shared module
- **Improve maintainability** - changes to shared functions only need to be made once
- **Enhance readability** - notebooks focus on analysis rather than utility definitions
- **Ensure consistency** - all notebooks use the same implementations

See [REFACTORING_SUMMARY.md](REFACTORING_SUMMARY.md) for detailed information.

## Key Differences from Main Library

These notebooks represent the initial prototype phase. The main PharmaToxAI library in `../src/pharmatoxai/` provides:
- Production-ready, tested implementations
- More comprehensive APIs
- Better error handling
- Integration with standard QSAR workflows

Refer to the main library for production use. These notebooks serve as:
- Examples and tutorials
- Proof-of-concept implementations
- Experimental workflows

## Contributing

When modifying notebooks:
1. Use functions from `notebook_utils.py` rather than defining them inline
2. Document any new shared functions in `notebook_utils.py`
3. Keep notebooks focused on their specific analysis tasks
4. Update NOTEBOOKS_ABSTRACT.md if adding new functionality

## Support

For questions or issues:
- Check [NOTEBOOKS_ABSTRACT.md](NOTEBOOKS_ABSTRACT.md) for detailed notebook documentation
- See main project README for general PharmaToxAI information
- Review [REFACTORING_SUMMARY.md](REFACTORING_SUMMARY.md) for code organization details
