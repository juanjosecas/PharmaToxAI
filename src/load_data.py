"""
Data loading module.

This module provides robust dataset loading functionality for common file formats.
Returns pandas DataFrames without silent failures or automatic type conversions.
"""

from pathlib import Path
from typing import Optional
import warnings
import pandas as pd


def detect_separator(path: str, encoding: Optional[str] = None) -> str:
    """
    Detect the separator used in a CSV/TSV file.
    Tries common separators and chooses the one producing the most columns.
    
    Args:
        path: Path to the file
        encoding: Optional file encoding
        
    Returns:
        Detected separator character
        
    Raises:
        ValueError: If separator detection fails
    """
    separators = [',', ';', '\t', '|']
    max_cols = 0
    best_sep = None
    
    try:
        with open(path, 'r', encoding=encoding) as f:
            sample = ''.join([f.readline() for _ in range(5)])
    except Exception as e:
        raise ValueError(f"Failed to read file for separator detection: {e}")
    
    for sep in separators:
        try:
            df = pd.read_csv(pd.io.common.StringIO(sample), sep=sep, nrows=5)
            n_cols = len(df.columns)
            if n_cols > max_cols:
                max_cols = n_cols
                best_sep = sep
        except Exception:
            continue
    
    if best_sep is None or max_cols == 0:
        raise ValueError(f"Failed to detect separator in {path}")
    
    return best_sep


def load_csv_tsv(
    path: str,
    sep: Optional[str] = None,
    encoding: Optional[str] = None,
    **kwargs
) -> pd.DataFrame:
    """
    Load a CSV or TSV file into a pandas DataFrame.
    
    If sep is None, automatically detects the separator.
    Passes kwargs directly to pandas.read_csv.
    
    Args:
        path: Path to the CSV/TSV file
        sep: Separator character (auto-detected if None)
        encoding: File encoding (default: None uses pandas default)
        **kwargs: Additional arguments passed to pandas.read_csv
        
    Returns:
        Loaded DataFrame
        
    Raises:
        ValueError: If file cannot be loaded
    """
    if sep is None:
        sep = detect_separator(path, encoding)
    
    try:
        df = pd.read_csv(path, sep=sep, encoding=encoding, **kwargs)
        return df
    except Exception as e:
        raise ValueError(f"Failed to load CSV/TSV file {path}: {e}")


def _load_parquet(path: str, **kwargs) -> pd.DataFrame:
    """Load Parquet file."""
    try:
        return pd.read_parquet(path, **kwargs)
    except Exception as e:
        raise ValueError(f"Failed to load Parquet file {path}: {e}")


def _load_excel(path: str, **kwargs) -> pd.DataFrame:
    """Load Excel file."""
    try:
        return pd.read_excel(path, **kwargs)
    except Exception as e:
        raise ValueError(f"Failed to load Excel file {path}: {e}")


def _load_pickle(path: str, **kwargs) -> pd.DataFrame:
    """Load pickle file."""
    try:
        return pd.read_pickle(path, **kwargs)
    except Exception as e:
        raise ValueError(f"Failed to load pickle file {path}: {e}")


def _load_hdf(path: str, **kwargs) -> pd.DataFrame:
    """Load HDF5 file."""
    try:
        return pd.read_hdf(path, **kwargs)
    except Exception as e:
        raise ValueError(f"Failed to load HDF5 file {path}: {e}")


def load_dataframe(
    path: str,
    sep: Optional[str] = None,
    encoding: Optional[str] = None,
    **kwargs
) -> pd.DataFrame:
    """
    Load a dataset from various file formats into a pandas DataFrame.
    Supported: .csv, .tsv, .parquet, .xlsx, .xls, .pkl, .h5, .hdf5
    
    Args:
        path: Path to the data file
        sep: Separator for CSV/TSV (auto-detected if None)
        encoding: File encoding for CSV/TSV
        **kwargs: Additional arguments passed to pandas reader
        
    Returns:
        Loaded DataFrame
        
    Raises:
        ValueError: If file format is unsupported or loading fails
    """
    file_path = Path(path)
    if not file_path.exists():
        raise ValueError(f"File does not exist: {path}")
    suffix = file_path.suffix.lower()
    
    if suffix in ['.csv', '.tsv']:
        return load_csv_tsv(path, sep=sep, encoding=encoding, **kwargs)
    elif suffix == '.parquet':
        return _load_parquet(path, **kwargs)
    elif suffix in ['.xlsx', '.xls']:
        return _load_excel(path, **kwargs)
    elif suffix == '.pkl':
        return _load_pickle(path, **kwargs)
    elif suffix in ['.h5', '.hdf5']:
        return _load_hdf(path, **kwargs)
    else:
        raise ValueError(f"Unsupported file format: {suffix}")


def validate_dataframe(df: pd.DataFrame) -> None:
    """
    Validate that a DataFrame meets basic requirements.
    
    Checks:
    - DataFrame is not empty (has at least 1 row)
    - DataFrame has at least 1 column
    
    Args:
        df: DataFrame to validate
        
    Raises:
        ValueError: If validation fails
    """
    if len(df.columns) == 0:
        raise ValueError("DataFrame has no columns")
    
    if df.empty:
        raise ValueError("DataFrame is empty (0 rows)")
