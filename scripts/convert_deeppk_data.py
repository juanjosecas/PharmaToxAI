import pandas as pd
import pathlib
import logging
from pharmatoxai.curation import standard_smiles
from pharmatoxai.featurization import (
    calculate_descriptors_dataframe,
    generate_fingerprints_dataframe,
)

# Configuración simplificada y técnica
CONFIG = {
    "root_dir": "deepPK_datasets",
    "smiles_col": "smiles_standarized",
    "target_col": "label",
    "n_jobs": -1,  # Todos los cores para curación
    "features": {"descriptors": False, "fingerprints": False},
    "deduplicate": True,
}

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")


def process_pharmatox_pipeline(config: dict):
    root = pathlib.Path(config["root_dir"])

    for folder in root.iterdir():
        if not folder.is_dir():
            continue

        files = list(folder.glob("*.csv"))
        if not files:
            continue

        prefix = folder.name

        # 1. Carga masiva y limpieza de metadata innecesaria
        # 'group' se elimina al no ser requerido para el análisis
        combined_df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
        if "group" in combined_df.columns:
            combined_df.drop(columns=["group"], inplace=True)

        # 2. Curación Química y Deduplicación Estructural
        # Usa standard_smiles para: Canonizar, Tautomerizar, Neutralizar y Deduplicar
        # Se pasa target_col para que la deduplicación aplique la mediana si hay conflictos
        combined_df = standard_smiles(
            combined_df,
            smiles_col=config["smiles_col"],
            target_col=config["target_col"],
            n_jobs=config["n_jobs"],
            deduplicate=config["deduplicate"],
            deduplicate_method="median",
        )

        # 3. Detección Automática de Variable (Classification vs Regression)
        # Se fuerza Int64 (nullable) para soportar NaNs si los hubiera, o int64 si está limpio.
        target = config["target_col"]
        if target in combined_df.columns:
            unique_vals = combined_df[target].dropna().unique()
            if set(unique_vals).issubset({0, 1, 0.0, 1.0}):
                combined_df[target] = combined_df[target].astype(int)
                logging.info(
                    f"[{prefix}] Target '{target}' detectado como BINARIO (int)."
                )
            else:
                combined_df[target] = pd.to_numeric(
                    combined_df[target], errors="coerce"
                )
                logging.info(
                    f"[{prefix}] Target '{target}' detectado como CONTINUO (float)."
                )

        # 4. Featurización sobre la columna curada 'SMILES_clean'
        if config["features"]["descriptors"]:
            combined_df = calculate_descriptors_dataframe(
                combined_df, smiles_col="SMILES_clean"
            )

        if config["features"]["fingerprints"]:
            combined_df = generate_fingerprints_dataframe(
                combined_df, smiles_col="SMILES_clean"
            )

        # 5. Exportación
        combined_df.to_csv(folder / f"{prefix}.csv", index=False)
        combined_df.to_excel(folder / f"{prefix}.xlsx", index=False)

        logging.info(f"[{prefix}] Pipeline completado. N final: {len(combined_df)}")


if __name__ == "__main__":
    process_pharmatox_pipeline(CONFIG)
