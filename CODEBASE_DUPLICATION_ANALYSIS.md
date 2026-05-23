# PharmaToxAI Codebase Duplication & Overlap Analysis

**Analysis Date:** May 23, 2026  
**Scope:** `/src/pharmatoxai/` - All Python modules  
**Purpose:** Identify duplicate functions, overlapping functionality, and consolidation opportunities

---

## Executive Summary

The codebase contains **moderate duplication** across **7 key functional areas**. Most duplication is intentional (regular vs. neural network variants), but several functions are unnecessarily duplicated or could be consolidated. Total identified issues: **12 major groups**, affecting ~40 functions.

---

## CRITICAL DUPLICATES (High Priority)

### 1. **SMILES → RDKit Mol Conversion Functions**

#### Problem
Multiple identical/near-identical implementations of `smiles_to_mols` across three modules.

| Function | File | Location | Returns None for Invalid? | Documentation |
|----------|------|----------|--------------------------|-----------------|
| `smiles_to_mols()` | `featurization.py` | Line 41 | Yes (via `_smiles_to_mol`) | Moderate |
| `smiles_to_mols()` | `molfeat_featurization.py` | Line 43 | Yes (explicit check) | Good |
| `smiles_to_mols()` | `eda.py` | Line 688 | No (filters out Nones) | Minimal |

#### Comparison
```python
# featurization.py: Returns [None, Mol, None, ...] - preserves invalid indices
def smiles_to_mols(smiles_list: List[str]):
    return [_smiles_to_mol(smi) for smi in smiles_list]

# molfeat_featurization.py: Explicit NaN handling + returns pd.Series
def smiles_to_mols(smiles_list: Iterable[str] | pd.Series) -> list[Any | None]:
    smiles_series = _ensure_smiles_series(smiles_list)
    mols: list[Any | None] = []
    for smiles in smiles_series:
        if pd.isna(smiles):
            mols.append(None)
        else:
            mols.append(Chem.MolFromSmiles(str(smiles)))
    return mols

# eda.py: Silently filters - loses index alignment
def smiles_to_mols(smiles: Iterable[str]):
    mols = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            mols.append(mol)
    return mols
```

#### Issues
- **Index alignment loss** in `eda.py` version (doesn't preserve None for invalid SMILES)
- **Type inconsistency**: `eda.py` returns compact list, others preserve index positions
- **Redundant helper** `_smiles_to_mol` defined in both `featurization.py` and `visualization.py`

#### Recommendation
✅ **CONSOLIDATE TO:** `featurization.py` version (most robust)
- Preserves index alignment (critical for DataFrames)
- Handles NaN inputs explicitly
- Export as public API from `__init__.py` if not already done
- Fix `eda.py` to use centralized version OR if it truly needs filtering, document that behavior explicitly
- Remove duplicate `_smiles_to_mol` from `visualization.py` and import from `featurization`

#### Why One is Better
`molfeat_featurization.py` version is more defensive (explicit NaN checks), but `featurization.py` design (preserving None positions) is more appropriate for QSAR pipelines where index alignment is critical.

---

### 2. **Model Persistence: Regular vs. Neural Network Duplication**

#### Problem
**Two completely parallel implementations** for saving/loading models with near-identical logic.

| Aspect | `model_persistence.py` | `nn_model_persistence.py` |
|--------|----------------------|--------------------------|
| Save function | `save_model()` | `save_nn_model()` |
| Load function | `load_model()` | `load_nn_model()` |
| File format | `.pkl` for model | `.pth` for torch weights |
| Metadata | `metadata.json` | `metadata.json` |
| Data saved | X_train/test, y_train/test | Same + scaler |
| Purpose | Regular sklearn models | PyTorch neural networks |

#### Comparison
```python
# model_persistence.py (lines 40-80)
def save_model(
    model, X_train, X_test, y_train, y_test,
    train_df=None, test_df=None, output_path="saved_models",
    model_name=None, scaler=None, ...
) -> Dict[str, str]:
    saved_files = {}
    model_path = os.path.join(full_path, "model.pkl")
    joblib.dump(model, model_path)  # sklearn models
    ...

# nn_model_persistence.py (lines 58-200)
def save_nn_model(
    model, X_train, X_test, y_train, y_test,
    train_df=None, test_df=None, output_path="saved_nn_models",
    model_name=None, scaler=None, ...
) -> Dict[str, str]:
    saved_files = {}
    model_path = os.path.join(full_path, "model.pth")
    torch.save(model.state_dict(), model_path)  # torch models
    ...
```

#### Issues
- **~80% code duplication** in save logic (directory structure, metadata, data saving)
- **~85% code duplication** in load logic
- Same metadata schema, same CSV format for data
- Maintenance burden: changes to metadata schema need updates in both files
- No shared utility functions for common operations

#### Recommendation
✅ **CREATE ABSTRACTION LAYER:**
```python
# NEW: src/pharmatoxai/model_persistence_base.py
def _save_model_data_common(
    X_train, X_test, y_train, y_test, train_df, test_df,
    full_path, feature_names, metadata_dict
):
    """Shared logic for saving data, metadata, and CSVs"""
    # X_train.csv, X_test.csv, y_train.csv, y_test.csv
    # train_df.csv, test_df.csv
    # metadata.json
    # Return dict of saved paths

def _load_model_data_common(model_path):
    """Shared logic for loading metadata, CSVs, etc."""
    # Load and validate all data
    # Return dict with loaded artifacts
```

Then both `save_model()` and `save_nn_model()` call the shared function, each handling only model-specific serialization:
```python
def save_model(...):
    # Save sklearn model via joblib
    joblib.dump(model, model_path)
    # Common data saving
    _save_model_data_common(...)

def save_nn_model(...):
    # Save torch model via torch.save
    torch.save(model.state_dict(), model_path)
    # Common data saving
    _save_model_data_common(...)
```

---

### 3. **Model Inference Functions: Regular vs. Neural Network**

#### Problem
**Parallel implementations** of `predict()` and `predict_nn_saved()` with shared logic.

| Function | File | Line | Model Type | Return Type |
|----------|------|------|-----------|------------|
| `predict()` | `inference.py` | 14 | sklearn | `predictions` or `(predictions, probabilities)` |
| `predict_nn_saved()` | `nn_inference.py` | 61 | PyTorch | Same structure |
| `batch_predict()` | `inference.py` | ~170 | sklearn | List or array of predictions |
| `batch_predict_nn()` | `nn_inference.py` | 196 | PyTorch | Same |

#### Issues
- **Duplicate validation logic** (feature checking, metadata loading)
- **Duplicate return handling** (proba vs. non-proba)
- **Duplicate error handling**
- Parameter names inconsistent: `return_proba` in both, but `manage_nan` only in NN version
- Batch prediction logic nearly identical

#### Recommendation
✅ **CONSOLIDATE:**
1. Create `_InferenceBase` with shared validation, feature checking, metadata loading
2. Subclass for each model type:
   - `SklearnPredictor(_InferenceBase)` - handles `.pkl` models
   - `NNPredictor(_InferenceBase)` - handles `.pth` models
3. Keep public API functions for backward compatibility:
   ```python
   def predict(model_path, X_new, return_proba=False):
       predictor = SklearnPredictor(model_path)
       return predictor.predict(X_new, return_proba)
   ```

---

### 4. **Internal Helper Functions: `_smiles_to_mol`**

#### Problem
**Identical 3-line function** defined in multiple files.

| File | Line | Implementation |
|------|------|----------------|
| `featurization.py` | 32 | `try: return Chem.MolFromSmiles(smiles) except: return None` |
| `visualization.py` | 35 | `try: return Chem.MolFromSmiles(smiles) except: return None` |
| `molfeat_featurization.py` | N/A (no _smiles_to_mol) | Uses Chem directly |

#### Recommendation
✅ **CONSOLIDATE TO:** `featurization.py` as `_smiles_to_mol()`  
Then in `visualization.py`:
```python
from pharmatoxai.featurization import _smiles_to_mol
# Remove local definition
```

---

## OVERLAPPING FUNCTIONALITY (Moderate Priority)

### 5. **NaN Handling Across Training Modules**

#### Problem
Multiple functions handle NaN values with similar but slightly different approaches.

| Module | Function | NaN Strategy | 
|--------|----------|--------------|
| `training.py` | `train_qsar_regression()` | `impute_nan` param: 'mean', 'median', 'mode', None |
| `nn_training.py` | `train_nn_regression()` | `manage_nan` param: 'median', 'mean', 'zero', None |
| `feature_cleaning.py` | `impute_median_train()` | Only median, train-only (safe) |
| `feature_cleaning.py` | `remove_nan_inf()` | Remove columns with >threshold NaN |

#### Issues
- **Inconsistent parameter names** (`impute_nan` vs. `manage_nan`)
- **Inconsistent behavior** (training.py doesn't validate against test data leakage clearly)
- **No single "recommended" function** for users to call
- Each module re-implements similar logic

#### Recommendation
✅ **CREATE:** `src/pharmatoxai/nan_handling.py`
```python
def impute_nans_safe(X_train, X_test, method='median'):
    """
    Safe NaN imputation: train-only statistics, apply to test.
    Never leaks information from test to train.
    """
    ...

def prepare_features_with_nan_handling(
    X_train, X_test, 
    method='median',
    remove_cols_threshold=0.2,
    manage_nan_strategy='impute'  # or 'drop_rows'
):
    """High-level API combining removal + imputation."""
    ...
```

Then update all references:
- `training.py`: `impute_nan` → unified behavior
- `nn_training.py`: `manage_nan` → unified behavior
- `feature_cleaning.py`: keep as low-level, document relationship

---

### 6. **Curation/Standardization Functions**

#### Problem
Multiple functions handle SMILES standardization with overlapping concerns.

| Function | File | Purpose | Scope |
|----------|------|---------|-------|
| `PharmaToxCurator.curate()` | `curation.py` | Class-based curation pipeline | Single SMILES |
| `standard_smiles()` | `curation.py` | Parallelized curation | DataFrame, n_jobs support |
| `_smiles_to_identity()` | `curation.py` | Simple standardization | Single SMILES, lightweight |
| `stdsmi()` | `curation.py` | (If exists - check __init__.py) | Unknown |

#### Issues
- **Unclear when to use which**: User confusion between `PharmaToxCurator` vs. `standard_smiles()`
- **Implicit wrapper**: `standard_smiles()` instantiates `PharmaToxCurator` internally
- **Different feature sets**: `_smiles_to_identity()` is minimal vs. full curator
- **Docstring clarity**: Which function is recommended API?

#### Recommendation
✅ **CLARIFY PUBLIC API:**
1. Document in `curation.py` docstring:
   - **For single molecules:** Use `PharmaToxCurator.curate()`
   - **For DataFrames (recommended):** Use `standard_smiles()` (parallelized)
   - **Internal only:** `_smiles_to_identity()` (no tautomerization, minimal)
2. Ensure `__init__.py` exports correct functions
3. Consider: Should `standard_smiles()` be the only public DataFrame method?
4. Add notebook example showing both use cases

---

### 7. **Regularization Parameters: Two Implementations**

#### Problem
**Both training modules** implement regularization with slight differences.

| Module | Function | Support |
|--------|----------|---------|
| `training.py` | `_apply_regularization_to_regressor()` | XGBoost, LightGBM, RF, etc. (~10 models) |
| `nn_training.py` | (None - no parallel function) | Only PyTorch models via config |

#### Issues
- Regularization applied inconsistently
- NN training cannot use same regularization API as sklearn training
- Different parameter names and scales

#### Recommendation
✅ **EXTEND:** Create unified `regularization.py` module:
```python
def apply_regularization(
    model,
    model_type: str,
    framework: str,  # 'sklearn' or 'pytorch'
    strength: float,
):
    """Universal regularization application."""
```

---

## WRAPPER FUNCTIONS (Low Priority - Design Pattern)

### 8. **Training Function Naming**

#### Problem
**Multiple public functions** for training that seem to overlap.

| Function | File | Line | Alias? |
|----------|------|------|--------|
| `train_model()` | `training.py` | Comment: "Legacy name, kept for backward compatibility" | Yes, for `train_qsar_model()` |
| `train_regression_model()` | `training.py` | ? | Different API |
| `train_qsar_model()` | `training.py` | ~800 | Actual implementation |
| `train_qsar_regression()` | `training.py` | ~1200+ | Newer unified API |

#### Check
```python
# From __init__.py
"train_model": "pharmatoxai.training",  # Legacy
"train_regression_model": "pharmatoxai.training",
"train_qsar_model": "pharmatoxai.training",
"train_multiple_models": "pharmatoxai.training",  # Different purpose
```

#### Issues
- **Multiple entry points** for same functionality
- **Unclear which to use**: Legacy name still exported
- **Maintenance**: Bug fixes may need to happen in multiple functions

#### Recommendation
✅ **DOCUMENT DEPRECATION PATH:**
1. Keep `train_model()` but mark as `@deprecated`
2. Clarify in docstrings: "Use `train_qsar_model()` instead"
3. Plan removal in next major version
4. Same for `train_regression_model()` if it's a wrapper

---

## INTERNAL HELPER DUPLICATION (Minimal Impact)

### 9. **Array/DataFrame Conversion Helpers**

| Function | File | Purpose |
|----------|------|---------|
| `_to_numpy()` | `nn_training.py` | Convert to numpy |
| `_to_dataframe()` | `augmentation.py` | Convert to DataFrame |
| `_as_numeric_feature_array()` | `nn_training.py` | Force float64 numeric |
| Similar logic in `evaluation.py` | `_finite_regression_arrays()` | Filter NaN/inf |

#### Recommendation
✅ **CONSIDER:** Create `src/pharmatoxai/array_utils.py` for common conversions, but:
- **Low priority**: Only if same function is called >3 places
- Currently seems module-specific, so consolidation may reduce clarity

---

## SPLITTING FUNCTIONS (Legitimate Separation)

### 10. **Dataset Splitting Variants**

| Function | File | Purpose | Status |
|----------|------|---------|--------|
| `random_split()` | `splitting.py` | Baseline random |  Clear |
| `stratified_split()` | `splitting.py` | Activity-based stratification | Clear |
| `scaffold_split()` | `splitting.py` | Bemis-Murcko standard scaffold | Clear |
| `generic_scaffold_split()` | `splitting.py` | Topological scaffold | Clear |

#### Status
✅ **NO CONSOLIDATION NEEDED** - These are intentionally different strategies for different use cases. Keep as-is.

---

## FEATURIZATION FUNCTIONS (Intentional Separation)

### 11. **Three Featurization Modules**

| Module | Purpose | Status |
|--------|---------|--------|
| `featurization.py` | RDKit 2D descriptors, fingerprints, Mordred, PaDEL | Core, stable |
| `molfeat_featurization.py` | Optional molfeat wrapper (ECFP, FCFP, ChemBERTa, etc.) | Additive, optional dependency |
| `qm_featurization.py` | xTB quantum mechanical descriptors | Specialized, separate workflow |

#### Status
✅ **NO CONSOLIDATION NEEDED** - Intentional separation by dependency and use case.

---

## EVALUATION FUNCTIONS (Legitimate Separation)

### 12. **Applicability Domain & Metrics**

| Function | File | Purpose | Status |
|----------|------|---------|--------|
| Regression metrics | `evaluation.py` | R², MAE, RMSE, etc. | Clear |
| Classification metrics | `evaluation.py` | Accuracy, F1, AUC, etc. | Clear |
| AD methods | `evaluation.py` | Tversky, KNN distance, Mahal. | Clear |
| Test inference | `inference.py` | Load and predict | Clear |

#### Status
✅ **NO CONSOLIDATION NEEDED** - Functions are distinct and well-organized by task type.

---

## SUMMARY TABLE: Consolidation Recommendations

| Issue | Priority | Effort | Impact | File(s) |
|-------|----------|--------|--------|---------|
| **smiles_to_mols duplication** | 🔴 High | 2h | High (frequent use) | featurization.py, molfeat_featurization.py, eda.py |
| **Model persistence duplication** | 🔴 High | 4h | High (maintenance burden) | model_persistence.py, nn_model_persistence.py |
| **Inference duplication** | 🔴 High | 3h | High (maintenance burden) | inference.py, nn_inference.py |
| **_smiles_to_mol duplication** | 🟡 Medium | 0.5h | Low (internal function) | featurization.py, visualization.py |
| **NaN handling inconsistency** | 🟡 Medium | 3h | Medium (API clarity) | training.py, nn_training.py, feature_cleaning.py |
| **Curation API clarity** | 🟡 Medium | 1h | Medium (user confusion) | curation.py |
| **Regularization separation** | 🟡 Medium | 2h | Low (different frameworks) | training.py, nn_training.py |
| **Training function aliases** | 🟠 Low | 1h | Low (backward compat) | training.py |
| Splitting functions | ✅ None | — | — | Intentional separation |
| Featurization modules | ✅ None | — | — | Intentional separation |

---

## Consolidated Action Plan

### Phase 1 (Immediate - 2 days)
1. ✅ Consolidate `smiles_to_mols()` → use `featurization.py` version everywhere
2. ✅ Remove `_smiles_to_mol()` duplication → centralize in `featurization.py`
3. ✅ Document public API in `curation.py` (which functions to use)

### Phase 2 (Short-term - 1 week)
4. ✅ Create `model_persistence_base.py` with shared utilities
5. ✅ Refactor `save_model()` and `save_nn_model()` to use shared base
6. ✅ Refactor `load_model()` and `load_nn_model()` to use shared base
7. ✅ Create `inference_base.py` with shared utilities
8. ✅ Refactor `predict()` and `predict_nn_saved()` to use shared base

### Phase 3 (Medium-term - 2 weeks)
9. ✅ Unify NaN handling API across `training.py` and `nn_training.py`
10. ✅ Create `nan_handling.py` module with shared utilities
11. ✅ Deprecate redundant `train_*()` functions with warnings

### Phase 4 (Long-term - Consider)
12. ✅ Extend regularization to unified `regularization.py` (if needed)
13. ✅ Review export list in `__init__.py` after consolidations

---

## Files Most Affected by Consolidation

| File | Changes | Lines Affected |
|------|---------|----------------|
| `featurization.py` | Add public `smiles_to_mol()`, import in other modules | +5, -imports |
| `model_persistence.py` | Extract common functions to base module | -200 lines |
| `nn_model_persistence.py` | Extract common functions to base module | -200 lines |
| `inference.py` | Use shared base class | -150 lines |
| `nn_inference.py` | Use shared base class | -150 lines |
| `training.py` | Unify NaN handling, deprecate aliases | -50 lines, +10 deprecation warnings |
| `nn_training.py` | Use unified NaN handling | -100 lines |
| **NEW:** `model_persistence_base.py` | Shared save/load logic | +250 lines |
| **NEW:** `inference_base.py` | Shared prediction logic | +150 lines |
| **NEW:** `nan_handling.py` | Unified NaN utilities | +100 lines |
| `__init__.py` | Update imports, mark deprecated | +10 deprecations |
| `curation.py` | Documentation clarification | +20 lines |

---

## Testing Recommendations

After consolidation:
1. **Unit tests**: Ensure `smiles_to_mols()` behavior identical across calls
2. **Integration tests**: Verify model save/load produces identical results
3. **Inference tests**: Ensure predictions identical with old vs. new code path
4. **Backward compatibility**: Run all notebooks to verify no breakage
5. **Performance**: Verify no slowdown from refactoring

---

## Notes

- **Rationale for consolidation**: Reduces maintenance burden, fixes inconsistencies, improves code clarity
- **Backward compatibility**: Keep all public functions; mark as deprecated if needed
- **Testing coverage**: Ensure 100% test coverage on shared base functions
- **Documentation**: Update docstrings to reflect unified APIs
