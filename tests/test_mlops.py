import pandas as pd
from pathlib import Path
from unittest.mock import MagicMock
from fastapi.testclient import TestClient

from src.data_prep import load_config, generate_and_prepare_data
from src.api import app, ml_artifacts


def test_config_and_data_preparation():
    """Vérifie que le pipeline de données génère les fichiers et colonnes attendus sans valeurs nulles."""
    cfg = load_config()
    generate_and_prepare_data(cfg)

    train_path = Path(cfg["data"]["train_path"])
    test_path = Path(cfg["data"]["test_path"])
    assert train_path.exists(), "train.csv manquant"
    assert test_path.exists(), "test.csv manquant"

    train_df = pd.read_csv(train_path)
    expected_cols = ["age", "annual_income", "loan_amount", "late_payments", "debt_to_income", "default_risk"]
    assert list(train_df.columns) == expected_cols
    assert train_df.isnull().sum().sum() == 0, "Valeurs nulles détectées dans train.csv"


def test_api_predict_valid_and_invalid_payload():
    """Teste l'endpoint /predict avec un mock du modèle (test unitaire rapide sans dépendre du serveur MLflow)."""
    mock_model = MagicMock()
    mock_model.predict.return_value = [0]
    mock_model.predict_proba.return_value = [[0.88, 0.12]]

    ml_artifacts["model"] = mock_model
    ml_artifacts["model_uri"] = "models:/CreditRiskClassifier@champion"

    client = TestClient(app)

    # 1. Requête valide -> 200 OK + calcul correct du ratio debt_to_income
    valid_payload = {
        "age": 35,
        "annual_income": 50000,
        "loan_amount": 10000,
        "late_payments": 0,
    }
    response = client.post("/predict", json=valid_payload)
    assert response.status_code == 200
    body = response.json()
    assert body["default_risk"] == 0
    assert body["debt_to_income"] == 0.2
    assert "APPROUVÉ" in body["decision"]

    # 2. Requête invalide (âge < 18) -> bloquée par Pydantic (422)
    invalid_payload = {
        "age": 15,
        "annual_income": 50000,
        "loan_amount": 10000,
        "late_payments": 0,
    }
    bad_response = client.post("/predict", json=invalid_payload)
    assert bad_response.status_code == 422