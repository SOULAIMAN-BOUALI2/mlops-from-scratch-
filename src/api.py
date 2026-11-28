import csv
from datetime import datetime
from pathlib import Path
from contextlib import asynccontextmanager

import yaml
import pandas as pd
import mlflow.sklearn
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


# Dictionnaire global pour stocker le modèle chargé en mémoire
ml_artifacts = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Charge le modèle @champion depuis le Model Registry MLflow au démarrage de l'API."""
    cfg = load_config()
    mlflow.set_tracking_uri(cfg["mlflow"]["tracking_uri"])
    model_name = cfg["mlflow"]["registered_model_name"]
    model_uri = f"models:/{model_name}@champion"

    print(f"[API STARTUP] Chargement du modèle depuis MLflow : {model_uri} ...")
    ml_artifacts["model"] = mlflow.sklearn.load_model(model_uri)
    ml_artifacts["model_uri"] = model_uri
    print("[API STARTUP] Modèle @champion prêt à servir !")
    yield
    ml_artifacts.clear()


app = FastAPI(
    title="Credit Risk Scoring API (MLOps)",
    description="Service de prédiction de défaut de paiement connecté au Model Registry MLflow.",
    version="1.0.0",
    lifespan=lifespan,
)


# 1. Contrat de validation des données entrantes (Pydantic)
class ClientApplication(BaseModel):
    age: int = Field(..., ge=18, le=100, description="Âge du client (entre 18 et 100 ans)")
    annual_income: float = Field(..., gt=0, description="Revenu annuel en MAD/EUR (> 0)")
    loan_amount: float = Field(..., gt=0, description="Montant du prêt demandé (> 0)")
    late_payments: int = Field(..., ge=0, description="Nombre de retards de paiement passés")


class PredictionResponse(BaseModel):
    default_risk: int
    default_probability: float
    decision: str
    debt_to_income: float
    model_used: str


def log_prediction_to_csv(row_dict: dict, log_path: str = "logs/predictions.csv"):
    """Sauvegarde chaque prédiction en production pour le futur monitoring du Data Drift."""
    Path("logs").mkdir(exist_ok=True)
    file_exists = Path(log_path).exists()
    with open(log_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row_dict.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)


@app.get("/health")
def health_check():
    """Endpoint de santé utilisé par Docker/Kubernetes."""
    return {"status": "healthy", "model_loaded": ml_artifacts.get("model_uri")}


@app.post("/predict", response_model=PredictionResponse)
def predict_credit_risk(client: ClientApplication):
    model = ml_artifacts.get("model")
    if model is None:
        raise HTTPException(status_code=503, detail="Modèle non disponible")

    # Feature engineering identique à data_prep.py (évite le Training-Serving Skew)
    dti = round(client.loan_amount / client.annual_income, 4)

    # IMPORTANT : respecter l'ordre exact des colonnes d'entraînement + type float
    features_df = pd.DataFrame([{
        "age": float(client.age),
        "annual_income": float(client.annual_income),
        "loan_amount": float(client.loan_amount),
        "late_payments": float(client.late_payments),
        "debt_to_income": float(dti),
    }])

    pred_class = int(model.predict(features_df)[0])
    pred_proba = round(float(model.predict_proba(features_df)[0][1]), 4)
    decision = "REFUSÉ (Risque élevé)" if pred_class == 1 else "APPROUVÉ (Risque faible)"

    # Journalisation pour le monitoring (Étape 4)
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "age": client.age,
        "annual_income": client.annual_income,
        "loan_amount": client.loan_amount,
        "late_payments": client.late_payments,
        "debt_to_income": dti,
        "default_risk": pred_class,
        "default_probability": pred_proba,
    }
    log_prediction_to_csv(log_entry)

    return PredictionResponse(
        default_risk=pred_class,
        default_probability=pred_proba,
        decision=decision,
        debt_to_income=dti,
        model_used=ml_artifacts["model_uri"],
    )