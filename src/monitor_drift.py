import yaml
import numpy as np
import pandas as pd
from pathlib import Path

from evidently import Report
from evidently.presets import DataDriftPreset


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def simulate_production_traffic(reference_df: pd.DataFrame, drift: bool = True) -> pd.DataFrame:
    """Simule un batch de trafic en production (avec ou sans dérive économique)."""
    rng = np.random.default_rng(99)
    n_prod = 400
    prod_df = reference_df.drop(columns=["default_risk"], errors="ignore").sample(n=n_prod, random_state=99).copy()
    
    if drift:
        # Simulation d'un choc économique : revenus plus bas, prêts plus élevés, plus de retards
        prod_df["annual_income"] = (prod_df["annual_income"] * 0.72).clip(12000, 150000)
        prod_df["loan_amount"] = (prod_df["loan_amount"] * 1.25).clip(2000, 70000)
        prod_df["late_payments"] = prod_df["late_payments"] + rng.poisson(1.1, size=n_prod)
        prod_df["debt_to_income"] = np.round(prod_df["loan_amount"] / prod_df["annual_income"], 4)

    # Ajoute les vraies requêtes capturées par l'API FastAPI si disponibles
    log_file = Path("logs/predictions.csv")
    if log_file.exists():
        api_logs = pd.read_csv(log_file)[["age", "annual_income", "loan_amount", "late_payments", "debt_to_income"]]
        prod_df = pd.concat([prod_df, api_logs], ignore_index=True)

    return prod_df


def run_drift_monitoring():
    cfg = load_config()
    target_col = cfg["data"]["target_col"]

    # 1. Chargement des données de référence (entraînement)
    ref_df = pd.read_csv(cfg["data"]["train_path"]).drop(columns=[target_col])

    # 2. Récupération des données de production (simulées avec dérive + logs API)
    curr_df = simulate_production_traffic(ref_df, drift=True)

    # 3. Exécution de l'audit statistique Evidently AI
    report = Report(metrics=[DataDriftPreset()])
    snapshot = report.run(reference_data=ref_df, current_data=curr_df)

    # 4. Sauvegarde du rapport HTML interactif
    Path("reports").mkdir(exist_ok=True)
    report_path = "reports/data_drift_report.html"
    snapshot.save_html(report_path)

    # 5. Extraction du verdict JSON pour déclencher une alerte CI/CD ou un ré-entraînement
    result_dict = snapshot.dict()
    drift_metric = result_dict["metrics"][0]["value"]
    drifted_count = drift_metric["count"]
    drifted_share = round(drift_metric["share"] * 100, 1)

    print("\n================ RAPPORT DATA DRIFT (EVIDENTLY AI) ================")
    print(f"Rapport visuel généré : {report_path}")
    print(f"Colonnes en dérive    : {drifted_count} / {len(ref_df.columns)} ({drifted_share}%)")

    if drifted_share >= 50.0:
        print("[ALERTE MLOps] Data Drift critique détecté ! Ré-entraînement automatique recommandé.")
    else:
        print("[STATUT OK] Distribution stable, aucune action requise.")


if __name__ == "__main__":
    run_drift_monitoring()