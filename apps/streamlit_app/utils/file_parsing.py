from __future__ import annotations

from io import BytesIO, StringIO

import pandas as pd


def parse_uploaded_table(uploaded_file) -> pd.DataFrame:
    if uploaded_file is None:
        return pd.DataFrame()

    name = uploaded_file.name.lower()
    payload = uploaded_file.getvalue()

    if name.endswith(".csv"):
        return pd.read_csv(BytesIO(payload))

    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(BytesIO(payload))

    if name.endswith((".smi", ".txt")):
        text = payload.decode("utf-8")
        rows = []
        for line in text.splitlines():
            line = line.strip()
            if not line or line.lower().startswith("smiles"):
                continue
            parts = line.split()
            row = {"SMILES": parts[0]}
            if len(parts) > 1:
                row["name"] = " ".join(parts[1:])
            rows.append(row)
        return pd.DataFrame(rows)

    return pd.read_csv(StringIO(payload.decode("utf-8")))


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")
