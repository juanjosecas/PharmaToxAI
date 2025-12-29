"""
Utilities for structural analysis and visualization.

Includes:
- molecule drawing
- Bemis–Murcko scaffold extraction
- scaffold frequency plots
- scaffold diversity metrics
"""

from collections import Counter
from typing import Iterable, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from rdkit import Chem
from rdkit.Chem import Draw
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem import AllChem, DataStructs
from rdkit.Chem.Draw import rdMolDraw2D

def smiles_to_mols(smiles: Iterable[str]) -> List[Chem.Mol]:
    """
    Convert SMILES iterable to valid RDKit molecules.
    Args:
        smiles: Iterable of SMILES strings
    Returns:
        List of RDKit Mol objects
    
    Example:
        mols = smiles_to_mols(["CCO", "c1ccccc1", "invalid_smiles"])
    
    if we have a Pandas with a SMILES column, we can do:
        mols = smiles_to_mols(df["SMILES"])
    
    then we add the column to the dataframe:
        df["Molecule"] = mols
    
    """
    mols = []
    for smi in smiles:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            mols.append(mol)
    return mols


def plot_molecules(
    mols: List[Chem.Mol],
    legends: List[str] | None = None,
    n_cols: int = 5,
    mol_size: tuple = (200, 200),
):
    """
    Plot a grid of molecules.
    Args:
        mols: List of RDKit Mol objects
        legends: Optional list of legends for each molecule
        n_cols: Number of columns in the grid
        mol_size: Size of each molecule image (width, height)
    Returns:
        RDKit image object with the plotted molecules

    example:
        img = plot_molecules(mol_list, legends=["Mol1", "Mol2"], n_cols=3)
        img.show()
    """
    return Draw.MolsToGridImage(
        mols,
        molsPerRow=n_cols,
        subImgSize=mol_size,
        legends=legends,
        useSVG=False
    )


def get_scaffold(mol: Chem.Mol) -> str | None:
    """
    Return Bemis–Murcko scaffold as SMILES.
    
    Args:
        mol: RDKit Mol object
    Returns:
        Scaffold SMILES or None if not found

    Example:
        scaffold_smi = get_scaffold(mol)
    

    """
    try:
        scaffold = MurckoScaffold.GetScaffoldForMol(mol)
        if scaffold.GetNumAtoms() == 0:
            return None
        return Chem.MolToSmiles(scaffold, canonical=True)
    except Exception:
        return None


def compute_scaffolds(smiles: Iterable[str]) -> pd.Series:

    """
    Compute Bemis–Murcko scaffolds for a list of SMILES strings.    

    Args:
        smiles: Iterable of SMILES strings

    Returns:
        Pandas Series of scaffold SMILES

    Example:
        scaffold_series = compute_scaffolds(smiles_list)

    """

    mols = smiles_to_mols(smiles)
    scaffolds = [get_scaffold(m) for m in mols]

    return pd.Series(scaffolds, name="scaffold").dropna()

def plot_scaffold_frequencies(
    scaffold_series: pd.Series,
    top_n: int = 10
):
    """
    Barplot of most frequent Bemis–Murcko scaffolds.
    Args:
        scaffold_series: Series of scaffold SMILES
        top_n: Number of top scaffolds to plot
    Returns:
        None (displays plot)
    """
    counts = scaffold_series.value_counts().head(top_n)

    plt.figure(figsize=(6, 4))
    plt.barh(range(len(counts)), counts.values)
    plt.yticks(range(len(counts)), counts.index)
    plt.xlabel("Count")
    plt.title("Top Bemis–Murcko scaffolds")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()


def plot_top_scaffolds(
    scaffold_series: pd.Series,
    top_n: int = 12,
    n_cols: int = 4
):
    """
    Plot the most frequent Bemis–Murcko scaffolds.

    Args:
        scaffold_series: Series of scaffold SMILES
        top_n: Number of top scaffolds to plot
        n_cols: Number of columns in the grid plot
    Returns:
        RDKit image object with the plotted scaffolds

    example:
        img = plot_top_scaffolds(scaffold_series, top_n=9, n_cols=3)
        img.show()

    """
    top_scaffolds = scaffold_series.value_counts().head(top_n).index
    mols = [Chem.MolFromSmiles(smi) for smi in top_scaffolds]
    legends = [f"n={scaffold_series.value_counts()[smi]}" for smi in top_scaffolds]

    return plot_molecules(mols, legends=legends, n_cols=n_cols)


def scaffold_diversity(scaffold_series: pd.Series) -> dict:
    """
    Basic scaffold diversity metrics.

    Args:
        scaffold_series: Series of scaffold SMILES

    Returns:
        Dictionary with diversity metrics
    Example:
        metrics = scaffold_diversity(scaffold_series)
    """
    n_mols = scaffold_series.shape[0]
    counts = scaffold_series.value_counts()

    return {
        "n_molecules": n_mols, # Total number of molecules, are really the number of SMILES processed?
        "n_scaffolds": counts.size,
        "scaffold_to_mol_ratio": counts.size / n_mols,
        "top_scaffold_fraction": counts.iloc[0] / n_mols
    }


def intra_scaffold_similarity(smiles: List[str], radius=2, nbits=2048):

    """
    Compute pairwise Tanimoto similarities within a set of molecules sharing the same scaffold.

    Args:
        smiles: List of SMILES strings
        radius: Radius of the Morgan fingerprint (default: 2)
        nbits: Number of bits in the fingerprint (default: 2048)
    Returns:
        Numpy array of pairwise Tanimoto similarities

    Example:
        sims = intra_scaffold_similarity(smiles_list)



    """


    mols = smiles_to_mols(smiles)
    fps = [
        AllChem.GetMorganFingerprintAsBitVect(m, radius, nBits=nbits)
        for m in mols
    ]

    sims = []
    for i in range(len(fps)):
        sims.extend(DataStructs.BulkTanimotoSimilarity(fps[i], fps[i+1:]))

    return np.array(sims)


