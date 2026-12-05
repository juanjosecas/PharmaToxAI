"""
Data loading module.

This module provides robust dataset loading functionality for common file formats.
Returns pandas DataFrames without silent failures or automatic type conversions.
"""

import pandas as pd
from io import StringIO
from pathlib import Path
from typing import Literal, Optional

import warnings
warnings.filterwarnings("ignore", category=DeprecationWarning)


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

    Example:
        sep = detect_separator("data.csv")
    """
    separators = [",", ";", "\t", "|"]
    max_cols = 0
    best_sep = None

    try:
        with open(path, "r", encoding=encoding) as f:
            sample = "".join([f.readline() for _ in range(5)])
    except Exception as e:
        raise ValueError(f"Failed to read file for separator detection: {e}")

    for sep in separators:
        try:
            df = pd.read_csv(StringIO(sample), sep=sep, nrows=5)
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
    pubchem_metadata: Literal["drop", "keep"] = "drop",
    **kwargs,
) -> pd.DataFrame:
    """
    Load a CSV or TSV file into a pandas DataFrame.

    If sep is None, automatically detects the separator.
    Passes kwargs directly to pandas.read_csv.

    Args:
        path: Path to the CSV/TSV file
        sep: Separator character (auto-detected if None)
        encoding: File encoding (default: None uses pandas default)
        pubchem_metadata: Drop PubChem RESULT_* metadata rows and warn, or keep them
        **kwargs: Additional arguments passed to pandas.read_csv

    Returns:
        Loaded DataFrame

    Raises:
        ValueError: If file cannot be loaded

    Example:
        df = load_csv_tsv("data.tsv")
    """
    if pubchem_metadata not in ("drop", "keep"):
        raise ValueError("pubchem_metadata must be either 'drop' or 'keep'")

    if sep is None:
        sep = detect_separator(path, encoding)

    try:
        df = pd.read_csv(path, sep=sep, encoding=encoding, **kwargs)
    except Exception as e:
        raise ValueError(f"Failed to load CSV/TSV file {path}: {e}")

    pubchem_tag_index = next(
        (
            index
            for index, column in enumerate(df.columns)
            if str(column).strip().lstrip("\ufeff").upper() == "PUBCHEM_RESULT_TAG"
        ),
        None,
    )
    if pubchem_tag_index is None or pubchem_metadata == "keep":
        return df

    metadata_rows = (
        df.iloc[:, pubchem_tag_index]
        .astype("string")
        .str.strip()
        .str.startswith("RESULT_", na=False)
    )
    metadata_count = int(metadata_rows.sum())
    if metadata_count:
        warnings.warn(
            f"Detected {metadata_count} PubChem metadata rows (RESULT_*); "
            "they were excluded. Pass pubchem_metadata='keep' to retain them.",
            UserWarning,
            stacklevel=2,
        )
        return df.loc[~metadata_rows].reset_index(drop=True)
    return df


def _load_parquet(path: str, **kwargs) -> pd.DataFrame:
    """
    Load Parquet file.

    Example:
        df = _load_parquet("data.parquet")
    """
    try:
        return pd.read_parquet(path, **kwargs)
    except Exception as e:
        raise ValueError(f"Failed to load Parquet file {path}: {e}")


def _load_excel(path: str, **kwargs) -> pd.DataFrame:
    """
    Load Excel file.

    Example:
        df = _load_excel("data.xlsx")
    """
    try:
        return pd.read_excel(path, **kwargs)
    except Exception as e:
        raise ValueError(f"Failed to load Excel file {path}: {e}")


def _load_pickle(path: str, **kwargs) -> pd.DataFrame:
    """
    Load pickle file.

    Example:
        df = _load_pickle("data.pkl")
    """
    try:
        return pd.read_pickle(path, **kwargs)
    except Exception as e:
        raise ValueError(f"Failed to load pickle file {path}: {e}")


def _load_hdf(path: str, **kwargs) -> pd.DataFrame:
    """
    Load HDF5 file.

    Example:
        df = _load_hdf("data.h5")
    """
    try:
        return pd.read_hdf(path, **kwargs)
    except Exception as e:
        raise ValueError(f"Failed to load HDF5 file {path}: {e}")
    
def _load_json(path: str, **kwargs) -> pd.DataFrame:
    """
    Load JSON file.

    Example:
        df = _load_json("data.json")
    """
    try:
        return pd.read_json(path, **kwargs)
    except Exception as e:
        raise ValueError(f"Failed to load JSON file {path}: {e}")
    
def _load_sql(path: str, **kwargs) -> pd.DataFrame:
    """
    Load SQL database.

    Example:
        df = _load_sql("data.db", query="SELECT * FROM table")
    """
    try:
        import sqlalchemy
        engine = sqlalchemy.create_engine(path)
        query = kwargs.get("query")
        if query is None:
            raise ValueError("SQL loading requires a 'query' argument")
        return pd.read_sql_query(query, engine)
    except Exception as e:
        raise ValueError(f"Failed to load SQL database {path}: {e}")
    
def load_data_from_url(url: str, sep: Optional[str] = None, encoding: Optional[str] = None, **kwargs) -> pd.DataFrame:
    """
    Load data from a URL.

    Args:
        url: URL to the data file. Should be a direct link to a supported file format (e.g., .csv, .tsv, .parquet, .xlsx, .xls, .pkl, .h5, .hdf5, .json).
        sep: Separator for CSV/TSV (auto-detected if None)
        encoding: File encoding for CSV/TSV
        **kwargs: Additional arguments passed to pandas reader
    Returns:
        Loaded DataFrame
    Raises:
        ValueError: If loading fails or URL is invalid
    Example:
        df = load_data_from_url("https://example.com/data.csv")
    """
    try:
        return load_data(url, sep=sep, encoding=encoding, **kwargs)
    except Exception as e:
        raise ValueError(f"Failed to load data from URL {url}: {e}")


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

    Example:
        validate_dataframe(df)
    """
    if len(df.columns) == 0:
        raise ValueError("DataFrame has no columns")

    if df.empty:
        raise ValueError("DataFrame is empty (0 rows)")


def load_data(
    path: str,
    sep: Optional[str] = None,
    encoding: Optional[str] = None,
    validate=True,
    pubchem_metadata: Literal["drop", "keep"] = "drop",
    **kwargs,
) -> pd.DataFrame:
    """
    Load a dataset from various file formats into a pandas DataFrame.
    Supported: .csv, .tsv, .parquet, .xlsx, .xls, .pkl, .h5, .hdf5, .json, .db, URL

    Args:
        path: Path to the data file
        sep: Separator for CSV/TSV (auto-detected if None)
        encoding: File encoding for CSV/TSV
        **kwargs: Additional arguments passed to pandas reader

    Returns:
        Loaded DataFrame

    Raises:
        ValueError: If file format is unsupported or loading fails

    Example:
        df = load_data("data.csv")
    """  
    file_path = Path(path)
    if not file_path.exists():
        raise ValueError(f"File does not exist: {path}")
    suffix = file_path.suffix.lower()

    if suffix in [".csv", ".tsv"]:
        df = load_csv_tsv(
            path,
            sep=sep,
            encoding=encoding,
            pubchem_metadata=pubchem_metadata,
            **kwargs,
        )
    elif suffix == ".parquet":
        df = _load_parquet(path, **kwargs)
    elif suffix in [".xlsx", ".xls"]:
        df = _load_excel(path, **kwargs)
    elif suffix == ".pkl":
        df = _load_pickle(path, **kwargs)
    elif suffix in [".h5", ".hdf5"]:
        df = _load_hdf(path, **kwargs)
    elif suffix == ".json":
        df = _load_json(path, **kwargs)
    elif suffix == ".db":
        df = _load_sql(path, **kwargs)
    else:
        raise ValueError(f"Unsupported file format: {suffix}")

    if validate:
        validate_dataframe(df)

    return df

def save_data(
    df: pd.DataFrame, path: str, sep: Optional[str] = None, encoding: Optional[str] = None, **kwargs
) -> None:
    """
    Save a pandas DataFrame to various file formats.
    Supported: .csv, .tsv, .parquet, .xlsx, .xls, .pkl, .h5, .hdf5

    Args:
        df: DataFrame to save
        path: Path to save the file
        sep: Separator for CSV/TSV (used if saving as CSV/TSV)
        encoding: File encoding for CSV/TSV
        **kwargs: Additional arguments passed to pandas writer
    Raises:
        ValueError: If file format is unsupported or saving fails

    Example:
        save_data(df, "data.parquet")
    """

    file_path = Path(path)
    suffix = file_path.suffix.lower()

    try:
        if suffix in [".csv", ".tsv"]:
            if sep is None:
                sep = detect_separator(path, encoding)
            df.to_csv(path, sep=sep, encoding=encoding, index=False, **kwargs)
            return
        if suffix == ".parquet":
            df.to_parquet(path, **kwargs)
            return
        if suffix in [".xlsx", ".xls"]:
            df.to_excel(path, index=False, **kwargs)
            return
        if suffix == ".pkl":
            df.to_pickle(path, **kwargs)
            return
        if suffix in [".h5", ".hdf5"]:
            df.to_hdf(path, key='data', index=False, **kwargs)
            return
        if suffix == ".json":
            df.to_json(path, orient='records', lines=True, **kwargs)
            return

        raise ValueError(f"Unsupported file format: {suffix}")
    except Exception as e:
        raise ValueError(f"Failed to save DataFrame to {path}: {e}")
