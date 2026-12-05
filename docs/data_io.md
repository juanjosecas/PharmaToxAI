# Data I/O Module

## Overview

The `data_io` module provides simple and reliable functions for loading and saving datasets in various formats. It supports automatic format detection, separator detection for text files, and validation to ensure data quality.

## Theory

Loading data is the first step in any QSAR workflow. The module handles common file formats used in scientific computing and provides automatic detection to reduce errors. It validates that loaded data contains actual information (non-empty, with columns) before returning.

## Main Functions

### `load_data()`

Load datasets from various file formats into a pandas DataFrame.

**Supported formats:**
- CSV and TSV (`.csv`, `.tsv`) - with automatic separator detection
- Parquet (`.parquet`) - efficient binary format
- Excel (`.xlsx`, `.xls`) - spreadsheet files
- Pickle (`.pkl`) - Python serialized format
- HDF5 (`.h5`, `.hdf5`) - hierarchical data format

**Parameters:**
- `path` (str): Path to the data file
- `sep` (str, optional): Separator for CSV/TSV files. If None, automatically detected
- `encoding` (str, optional): File encoding for text files. Default is None (uses pandas default)
- `validate` (bool): If True, validates that DataFrame is not empty. Default True
- `pubchem_metadata` (`"drop"` or `"keep"`): For CSV/TSV files with a `PUBCHEM_RESULT_TAG` column, drop `RESULT_*` metadata rows and warn, or keep them. Default `"drop"`.
- `**kwargs`: Additional arguments passed to pandas reader functions

**Returns:**
- `pd.DataFrame`: Loaded dataset

**Raises:**
- `ValueError`: If file format is unsupported, file cannot be loaded, or validation fails
- `FileNotFoundError`: If file does not exist

**Example:**
```python
from pharmatoxai.data_io import load_data

# Load CSV with automatic separator detection
df = load_data('data/molecules.csv')

# Load TSV with explicit separator
df = load_data('data/molecules.tsv', sep='\t')

# Load Excel file
df = load_data('data/molecules.xlsx')

# Load Parquet file
df = load_data('data/molecules.parquet')

# Pass additional pandas arguments
df = load_data('data/molecules.csv', nrows=1000, skiprows=5)

# PubChem result metadata rows are excluded by default, with a warning
df = load_data('AID_462739_datatable_all.csv')

# Retain PubChem metadata rows when inspecting the original export
raw_df = load_data('AID_462739_datatable_all.csv', pubchem_metadata='keep')
```

### `save_data()`

Save a pandas DataFrame to various file formats.

**Supported formats:** Same as `load_data()`

**Parameters:**
- `df` (pd.DataFrame): DataFrame to save
- `path` (str): Path where the file will be saved
- `sep` (str, optional): Separator for CSV/TSV files
- `encoding` (str, optional): File encoding for text files
- `**kwargs`: Additional arguments passed to pandas writer functions

**Returns:**
- None

**Raises:**
- `ValueError`: If file format is unsupported or saving fails

**Example:**
```python
from pharmatoxai.data_io import save_data
import pandas as pd

df = pd.DataFrame({'SMILES': ['CCO', 'CC'], 'Activity': [1.5, 2.3]})

# Save as CSV
save_data(df, 'output/molecules.csv')

# Save as Parquet (more efficient for large datasets)
save_data(df, 'output/molecules.parquet')

# Save as Excel
save_data(df, 'output/molecules.xlsx')
```

### `load_csv_tsv()`

Load CSV or TSV files with automatic separator detection.

**Parameters:**
- `path` (str): Path to the CSV/TSV file
- `sep` (str, optional): Separator character. If None, automatically detected
- `encoding` (str, optional): File encoding
- `pubchem_metadata` (`"drop"` or `"keep"`): Drop and warn about PubChem `RESULT_*` metadata rows, or retain them. Default `"drop"`.
- `**kwargs`: Additional arguments passed to `pandas.read_csv()`

**Returns:**
- `pd.DataFrame`: Loaded DataFrame

**Example:**
```python
from pharmatoxai.data_io import load_csv_tsv

# Automatic separator detection
df = load_csv_tsv('data/molecules.txt')

# Explicit separator
df = load_csv_tsv('data/molecules.csv', sep=',')
```

### PubChem CSV metadata

PubChem assay exports may include rows such as `RESULT_TYPE`, `RESULT_DESCR`,
and `RESULT_UNIT` between the column names and assay records. When the CSV has
a `PUBCHEM_RESULT_TAG` column, `load_data()` and `load_csv_tsv()` remove rows
whose result tag starts with `RESULT_` by default and emit a warning with the
number removed. This behavior is limited to files with that PubChem-specific
column; other CSV files are unchanged. Use `pubchem_metadata='keep'` to load
the original rows for inspection.

### `detect_separator()`

Detect the separator used in a CSV/TSV file by trying common separators and choosing the one that produces the most columns.

**Parameters:**
- `path` (str): Path to the file
- `encoding` (str, optional): File encoding

**Returns:**
- `str`: Detected separator character (`,`, `;`, `\t`, or `|`)

**Raises:**
- `ValueError`: If separator detection fails

**Example:**
```python
from pharmatoxai.data_io import detect_separator

# Detect separator
sep = detect_separator('data/molecules.txt')
print(f"Detected separator: {repr(sep)}")
```

### `validate_dataframe()`

Validate that a DataFrame meets basic requirements (non-empty, has columns).

**Parameters:**
- `df` (pd.DataFrame): DataFrame to validate

**Returns:**
- None

**Raises:**
- `ValueError`: If DataFrame has no columns or is empty (0 rows)

**Example:**
```python
from pharmatoxai.data_io import validate_dataframe

# Validate loaded data
validate_dataframe(df)  # Raises ValueError if invalid
```

## Common Use Cases

### Loading Different File Types

```python
from pharmatoxai.data_io import load_data

# CSV with comma separator
df = load_data('molecules.csv')

# TSV with tab separator
df = load_data('molecules.tsv')

# Excel spreadsheet
df = load_data('molecules.xlsx', sheet_name='Sheet1')

# Parquet (efficient for large datasets)
df = load_data('molecules.parquet')
```

### Handling Different Encodings

```python
# Latin-1 encoding (common in European datasets)
df = load_data('molecules.csv', encoding='latin-1')

# UTF-8 with BOM
df = load_data('molecules.csv', encoding='utf-8-sig')
```

### Working with Large Files

```python
# Load only first N rows
df = load_data('large_dataset.csv', nrows=10000)

# Skip rows at the beginning
df = load_data('molecules.csv', skiprows=10)

# Use Parquet for better performance
save_data(df, 'molecules.parquet')  # Save once
df = load_data('molecules.parquet')  # Fast loading
```

### Saving Results

```python
# After processing, save results
df_processed = process_molecules(df)
save_data(df_processed, 'processed_molecules.csv')

# Save intermediate results in efficient format
save_data(df_features, 'features.parquet')
```

## Best Practices

1. **Use Parquet for large datasets**: Parquet files are compressed and much faster to read/write than CSV
2. **Validate your data**: Always check the loaded DataFrame before processing
3. **Specify encoding if needed**: If you get encoding errors, try `encoding='latin-1'` or `encoding='utf-8-sig'`
4. **Save intermediate results**: Use `save_data()` to checkpoint your workflow
5. **Use automatic detection carefully**: For production code, explicitly specify separators

## Error Handling

```python
from pharmatoxai.data_io import load_data

try:
    df = load_data('molecules.csv')
    print(f"Loaded {len(df)} molecules")
except FileNotFoundError:
    print("File not found!")
except ValueError as e:
    print(f"Data validation error: {e}")
```

## Integration with Other Modules

The `data_io` module is typically used at the beginning of a QSAR workflow:

```python
from pharmatoxai.data_io import load_data
from pharmatoxai.curation import standard_smiles
from pharmatoxai.featurization import generate_fingerprints_dataframe

# 1. Load data
df = load_data('molecules.csv')

# 2. Curate SMILES
df_clean = standard_smiles(df, smiles_col='SMILES')

# 3. Generate features
df_features = generate_fingerprints_dataframe(df_clean, smiles_col='SMILES_clean')
```
