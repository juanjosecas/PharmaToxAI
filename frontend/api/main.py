from __future__ import annotations

from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from frontend.services.inference_service import DEFAULT_MODEL_PATH, descriptors_from_smiles, draw_smiles, predict_smiles


class PredictRequest(BaseModel):
    smiles: list[str]
    model_path: str | None = None


class DrawRequest(BaseModel):
    smiles: str


app = FastAPI(title="PharmaToxAI Frontend API")
app.mount("/static", StaticFiles(directory=str(Path(__file__).resolve().parents[1] / "static")), name="static")


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return (Path(__file__).resolve().parents[1] / "templates" / "index.html").read_text(encoding="utf-8")


@app.post("/predict")
def predict_endpoint(payload: PredictRequest):
    try:
        model_path = Path(payload.model_path) if payload.model_path else DEFAULT_MODEL_PATH
        return predict_smiles(payload.smiles, model_path)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/batch_predict")
async def batch_predict_endpoint(file: UploadFile = File(...), model_path: str | None = None):
    try:
        df = pd.read_csv(file.file)
        smiles_col = "SMILES" if "SMILES" in df.columns else df.columns[0]
        result = predict_smiles(df[smiles_col].astype(str).tolist(), Path(model_path) if model_path else DEFAULT_MODEL_PATH)
        out_df = pd.DataFrame(result["rows"])
        out_path = Path("/tmp/pharmatoxai_batch_predictions.csv")
        out_df.to_csv(out_path, index=False)
        return FileResponse(out_path, filename="batch_predictions.csv", media_type="text/csv")
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/descriptors")
def descriptors_endpoint(payload: PredictRequest):
    try:
        return {"rows": descriptors_from_smiles(payload.smiles)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/explain")
def explain_endpoint(payload: PredictRequest):
    return {"message": "SHAP explanation placeholder", "smiles_count": len(payload.smiles)}


@app.post("/draw")
def draw_endpoint(payload: DrawRequest):
    try:
        return {"image_base64": draw_smiles(payload.smiles)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
