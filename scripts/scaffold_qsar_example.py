"""Minimal scaffold-aware QSAR example. Replace CSV and column names.

Run: python scripts/scaffold_qsar_example.py --csv compounds.csv --target pIC50
Requires: pip install -e .  (and scikit-learn, rdkit, pandas)
"""
import argparse
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split

from pharmatoxai.scaffold_qsar import ScaffoldAwareQSAR, scaffold_key


def descriptors(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return [Descriptors.MolWt(mol), Descriptors.MolLogP(mol),
            Descriptors.TPSA(mol), Descriptors.NumHDonors(mol),
            Descriptors.NumHAcceptors(mol)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", required=True)
    parser.add_argument("--smiles", default="SMILES")
    parser.add_argument("--target", required=True)
    parser.add_argument("--out", default="scaffold_qsar.joblib")
    args = parser.parse_args()
    df = pd.read_csv(args.csv).dropna(subset=[args.smiles, args.target]).copy()
    # Replace this illustrative descriptor set with the existing PharmaToxAI
    # featurization pipeline for real experiments.
    features = df[args.smiles].map(descriptors)
    keep = features.notna()
    df = df.loc[keep].reset_index(drop=True)
    X = pd.DataFrame(features.loc[keep].tolist(),
                     columns=["MolWt", "LogP", "TPSA", "HBD", "HBA"])
    # Demonstration only: this is not an external validation protocol.
    train_idx, test_idx = train_test_split(
        range(len(df)), test_size=0.2, random_state=42)
    model = ScaffoldAwareQSAR(
        RandomForestRegressor(n_estimators=200, random_state=42),
        min_local_samples=20, similarity_threshold=0.4, local_weight=1.0)
    model.fit(X.iloc[train_idx], df[args.target].iloc[train_idx],
              df[args.smiles].iloc[train_idx])
    predictions = model.predict_with_routing(
        X.iloc[test_idx], df[args.smiles].iloc[test_idx])
    predictions.insert(0, args.smiles, df[args.smiles].iloc[test_idx].to_numpy())
    print(predictions.to_string(index=False))
    print("Local scaffolds:", len(model.local_models_))
    model.save(args.out)


if __name__ == "__main__":
    main()
