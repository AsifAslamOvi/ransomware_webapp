from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import Dict
import os
import pandas as pd

from .model import RansomwareModel, ModelNotReadyError

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
BACKEND_ROOT = os.path.abspath(os.path.join(APP_ROOT, ".."))
DATA_PATH = os.path.join(BACKEND_ROOT, "data", "data_file.csv")
ARTIFACT_PATH = os.path.join(BACKEND_ROOT, "artifacts", "model.joblib")

app = FastAPI(title="Ransomware Detection API", version="1.0.0")

# CORS for local dev (frontend on another port / opened as file)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

model = RansomwareModel(artifact_path=ARTIFACT_PATH)

class PredictRequest(BaseModel):
    features: Dict[str, float] = Field(..., description="Feature values (numeric).")

class PredictResponse(BaseModel):
    predicted_class: str
    benign_probability: float
    malicious_probability: float
    recommendation: list[str]
    used_features: Dict[str, float]

@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_loaded": model.is_loaded(),
        "artifact_path": ARTIFACT_PATH,
    }

@app.get("/features")
def features():
    # If model isn't trained yet, return fallback feature list so the UI can still render
    return {"features": model.expected_features_fallback()}

@app.get("/model_info")
def model_info():
    if not model.is_loaded():
        raise HTTPException(status_code=400, detail="Model is not loaded. Run backend/train.py first.")
    return model.info()

@app.get("/sample")
def sample():
    """
    Returns a random row from the dataset (feature values + true label).
    Useful for demo/testing without manual typing.
    """
    if not os.path.exists(DATA_PATH):
        raise HTTPException(status_code=404, detail=f"Dataset not found at: {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    row = df.sample(1, random_state=None).iloc[0]
    features = {k: float(row[k]) for k in model.expected_features_fallback()}
    return {
        "features": features,
        "true_benign": int(row["Benign"]),
        "note": "Benign=1 means benign. Benign=0 means malicious (ransomware-like).",
    }

@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        pred = model.predict(req.features)
    except ModelNotReadyError:
        raise HTTPException(status_code=400, detail="Model not trained yet. Run backend/train.py then restart API.")
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    recommendation = []
    if pred["predicted_label"] == 0:
        # 0 => malicious (ransomware-like)
        recommendation = [
            "Isolate the machine immediately (disconnect Wi‑Fi/Ethernet).",
            "Stop suspected processes (do NOT power off if you need forensic evidence).",
            "Disable shared drives and revoke network credentials.",
            "Preserve logs and samples for analysis (hashes, event logs).",
            "Restore from clean backups after wiping/reimaging.",
        ]
    else:
        recommendation = [
            "No ransomware indicators detected from the provided features.",
            "Keep your system patched and maintain regular offline backups.",
        ]

    return {
        "predicted_class": "Benign" if pred["predicted_label"] == 1 else "Malicious (Ransomware-like)",
        "benign_probability": pred["benign_probability"],
        "malicious_probability": pred["malicious_probability"],
        "recommendation": recommendation,
        "used_features": pred["used_features"],
    }
