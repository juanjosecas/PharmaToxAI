import argparse
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd


DEFAULT_SMILES = [
    "CCO",
    "c1ccccc1",
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1CCN(CC1)C2=NC=NC3=C2N=CN3C",
]


def load_smiles(input_csv: Optional[str], smiles_col: str, limit: int) -> List[str]:
    if input_csv is None:
        return DEFAULT_SMILES[:limit]

    df = pd.read_csv(input_csv)
    if smiles_col not in df.columns:
        raise ValueError(f"SMILES column '{smiles_col}' not found in {input_csv}")
    return df[smiles_col].dropna().astype(str).head(limit).tolist()


def build_mols(smiles_list: List[str], require_3d: bool) -> list:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mols = []
    for smiles in smiles_list:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            mols.append(None)
            continue

        if require_3d:
            mol = Chem.AddHs(mol)
            if AllChem.EmbedMolecule(mol, AllChem.ETKDG()) != 0:
                mols.append(None)
                continue
            AllChem.UFFOptimizeMolecule(mol, maxIters=200)
        mols.append(mol)
    return mols


def summarize_df(name: str, df: Optional[pd.DataFrame]) -> None:
    if df is None:
        print(f"{name}: skipped")
        return
    if df.empty:
        print(f"{name}: no descriptors generated")
        return
    sample_cols = ", ".join(df.columns[:8].astype(str))
    print(f"{name}: {df.shape[0]} molecules, {df.shape[1]} descriptors")
    if sample_cols:
        print(f"  columns sample: {sample_cols}")


def run_mordred(mols: list, include_3d: bool) -> Optional[pd.DataFrame]:
    try:
        from mordred import Calculator, descriptors
    except Exception as exc:
        print(f"mordred import failed: {exc}")
        return None

    calc = Calculator(descriptors, ignore_3D=not include_3d)
    valid_mols = [mol for mol in mols if mol is not None]
    if not valid_mols:
        return pd.DataFrame()
    return calc.pandas(valid_mols)


def run_qmdesc(mols: list) -> Optional[pd.DataFrame]:
    try:
        from qmdesc import QMDesc
    except Exception as exc:
        print(f"qmdesc import failed: {exc}")
        return None

    qmd = QMDesc()
    rows = []
    for mol in mols:
        if mol is None:
            continue
        try:
            desc = qmd(mol)
            if isinstance(desc, dict):
                rows.append(desc)
            elif hasattr(desc, "items"):
                rows.append(dict(desc.items()))
            else:
                rows.append({f"qmdesc_{idx}": val for idx, val in enumerate(desc)})
        except Exception as exc:
            print(f"qmdesc failed for a molecule: {exc}")
    return pd.DataFrame(rows)


def run_padel(smiles_list: List[str]) -> Optional[pd.DataFrame]:
    try:
        from padelpy import from_smiles
    except Exception as exc:
        print(f"padelpy import failed: {exc}")
        return None

    rows = []
    for smiles in smiles_list:
        try:
            desc = from_smiles(smiles, fingerprints=False)
        except TypeError:
            desc = from_smiles(smiles)
        except Exception as exc:
            print(f"padelpy failed for SMILES {smiles}: {exc}")
            continue

        if isinstance(desc, list):
            desc = desc[0] if desc else {}
        if isinstance(desc, dict):
            rows.append(desc)
    return pd.DataFrame(rows)


def write_output(
    df: Optional[pd.DataFrame], output_dir: Optional[str], name: str
) -> None:
    if output_dir is None or df is None or df.empty:
        return
    out_path = Path(output_dir) / f"{name}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {name} -> {out_path}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Test generation of Mordred, Mordred 3D, quantum, and PaDEL descriptors."
    )
    parser.add_argument("--input-csv", help="CSV with a SMILES column.")
    parser.add_argument("--smiles-col", default="SMILES", help="SMILES column name.")
    parser.add_argument("--limit", type=int, default=10, help="Max molecules to use.")
    parser.add_argument("--output-dir", help="Directory to write descriptor CSVs.")
    args = parser.parse_args()

    smiles_list = load_smiles(args.input_csv, args.smiles_col, args.limit)
    if not smiles_list:
        print("No SMILES found to process.")
        return 1

    mols_2d = build_mols(smiles_list, require_3d=False)
    mols_3d = build_mols(smiles_list, require_3d=True)

    mordred_2d = run_mordred(mols_2d, include_3d=False)
    summarize_df("mordred", mordred_2d)
    write_output(mordred_2d, args.output_dir, "mordred")

    mordred_3d = run_mordred(mols_3d, include_3d=True)
    summarize_df("mordred3d", mordred_3d)
    write_output(mordred_3d, args.output_dir, "mordred3d")

    qmdesc_df = run_qmdesc(mols_2d)
    summarize_df("quantum_qmdesc", qmdesc_df)
    write_output(qmdesc_df, args.output_dir, "quantum_qmdesc")

    padel_df = run_padel(smiles_list)
    summarize_df("padel", padel_df)
    write_output(padel_df, args.output_dir, "padel")

    return 0


if __name__ == "__main__":
    sys.exit(main())
