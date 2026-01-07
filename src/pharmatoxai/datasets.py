"""
Dataset loading utilities with integration for Therapeutics Data Commons (TDC).

This module provides convenient wrappers for loading curated ADMET datasets
from the Therapeutics Data Commons (PyTDC), facilitating reproducible
benchmarking and model validation.
"""

from typing import Optional, Literal
import pandas as pd


def _check_pytdc_installed():
    """Check if PyTDC is installed and raise informative error if not."""
    try:
        import tdc
    except ImportError:
        raise ImportError(
            "PyTDC is required for TDC functionality. "
            "Install it with: pip install PyTDC"
        )


def load_tdc_dataset(
    name: str,
    task_type: Literal["ADME", "Tox", "HTS"] = "ADME",
) -> pd.DataFrame:
    """
    Load a dataset from Therapeutics Data Commons (TDC).
    
    TDC provides curated, high-quality datasets for drug discovery tasks
    including ADME (absorption, distribution, metabolism, excretion),
    toxicity, and high-throughput screening.
    
    Args:
        name: Dataset name (e.g., 'Caco2_Wang', 'Lipophilicity_AstraZeneca',
              'hERG', 'AMES', 'LD50_Zhu')
        task_type: TDC task category:
            - 'ADME': ADME prediction tasks
            - 'Tox': Toxicity prediction tasks
            - 'HTS': High-throughput screening tasks
    
    Returns:
        DataFrame with at minimum:
            - 'Drug': SMILES strings
            - 'Y': Target values
        
        Some datasets may include additional metadata columns.
    
    Raises:
        ImportError: If PyTDC is not installed
        ValueError: If dataset name or task_type is invalid
    
    Example:
        >>> # Load Caco-2 permeability dataset
        >>> df = load_tdc_dataset('Caco2_Wang', task_type='ADME')
        >>> print(df.columns)
        Index(['Drug', 'Y'], dtype='object')
        >>> print(len(df))
        906
        
        >>> # Rename to standard column names
        >>> df = df.rename(columns={'Drug': 'SMILES', 'Y': 'Caco2'})
        
        >>> # Load hERG toxicity dataset
        >>> df_tox = load_tdc_dataset('hERG', task_type='Tox')
    
    Available ADME datasets (examples):
        - Caco2_Wang: Caco-2 cell permeability
        - Lipophilicity_AstraZeneca: Lipophilicity measurements
        - Solubility_AqSolDB: Aqueous solubility
        - HIA_Hou: Human intestinal absorption
        - Bioavailability_Ma: Oral bioavailability
        - BBB_Martins: Blood-brain barrier penetration
        - PPBR_AZ: Plasma protein binding rate
        - VDss_Lombardo: Volume distribution steady state
        - CYP2C9_Veith: CYP2C9 inhibition
        - CYP2D6_Veith: CYP2D6 inhibition
        - CYP3A4_Veith: CYP3A4 inhibition
        - CYP2C9_Substrate_CarbonMangels: CYP2C9 substrate
        - CYP2D6_Substrate_CarbonMangels: CYP2D6 substrate
        - CYP3A4_Substrate_CarbonMangels: CYP3A4 substrate
        - Half_Life_Obach: Drug half-life
        - Clearance_Hepatocyte_AZ: Hepatocyte clearance
        - Clearance_Microsome_AZ: Microsome clearance
    
    Available Tox datasets (examples):
        - hERG: hERG potassium channel blockage
        - AMES: Mutagenicity (Ames test)
        - DILI: Drug-induced liver injury
        - LD50_Zhu: Acute toxicity (LD50)
        - Carcinogens_Lagunin: Carcinogenicity
        - ClinTox: Clinical trial toxicity
        - Tox21: Tox21 challenge assays
    
    Note:
        Requires PyTDC installation: pip install PyTDC
        
        TDC datasets are version-controlled and periodically updated.
        For reproducibility, consider saving the loaded data locally
        after initial download.
        
        Full dataset catalog: https://tdcommons.ai/
    
    References:
        Huang et al. (2021) Therapeutics Data Commons: Machine Learning
        Datasets and Tasks for Drug Discovery and Development.
        arXiv:2102.09548
    """
    _check_pytdc_installed()
    
    from tdc.single_pred import ADME, Tox, HTS
    
    # Map task types to TDC classes
    task_class_map = {
        "ADME": ADME,
        "Tox": Tox,
        "HTS": HTS,
    }
    
    if task_type not in task_class_map:
        raise ValueError(
            f"Invalid task_type '{task_type}'. Must be one of: {list(task_class_map.keys())}"
        )
    
    try:
        # Load dataset
        task_class = task_class_map[task_type]
        data_loader = task_class(name=name)
        df = data_loader.get_data()
        
        return df
        
    except Exception as e:
        raise ValueError(
            f"Failed to load TDC dataset '{name}' with task_type '{task_type}'. "
            f"Error: {str(e)}\n"
            f"Check that the dataset name is correct and corresponds to the specified task type. "
            f"Available datasets: https://tdcommons.ai/"
        )


def list_tdc_datasets(
    task_type: Optional[Literal["ADME", "Tox", "HTS"]] = None,
) -> dict:
    """
    List available datasets in Therapeutics Data Commons.
    
    Args:
        task_type: Optional filter by task category ('ADME', 'Tox', 'HTS').
                   If None, returns datasets for all task types.
    
    Returns:
        Dictionary mapping task types to lists of available dataset names
    
    Raises:
        ImportError: If PyTDC is not installed
    
    Example:
        >>> datasets = list_tdc_datasets(task_type='ADME')
        >>> print(datasets['ADME'][:5])
        ['Caco2_Wang', 'Lipophilicity_AstraZeneca', ...]
        
        >>> all_datasets = list_tdc_datasets()
        >>> print(all_datasets.keys())
        dict_keys(['ADME', 'Tox', 'HTS'])
    
    Note:
        This function queries TDC metadata. For the most up-to-date list,
        visit: https://tdcommons.ai/
    """
    _check_pytdc_installed()
    
    from tdc.utils import retrieve_dataset_names
    
    if task_type is None:
        # Return all task types
        task_types = ["ADME", "Tox", "HTS"]
    else:
        task_types = [task_type]
    
    result = {}
    for task in task_types:
        try:
            dataset_names = retrieve_dataset_names(task)
            result[task] = dataset_names
        except Exception:
            result[task] = []
    
    return result
