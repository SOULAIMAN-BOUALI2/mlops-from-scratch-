import yaml
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient

from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    ConfusionMatrixDisplay,
)


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def evaluate_model(model, X_test, y_test) -> dict:
    """Calcule les métriques de performance sur le jeu de test."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
    }


def save_confusion_matrix(model, X_test, y_test, output_path: str):
    """Génère et sauvegarde l'image de la matrice de confusion."""
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=ax, cmap="Blues")
    ax.set_title("Matrice de Confusion (Test Set)")
    plt.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def run_training():
    cfg = load_config()
    data_cfg = cfg["data"]
    mlflow_cfg = cfg["mlflow"]

    # 1. Connexion au serveur MLflow
    mlflow.set_tracking_uri(mlflow_cfg["tracking_uri"])
    mlflow.set_experiment(mlflow_cfg["experiment_name"])

    # 2. Chargement des données préparées à l'étape 1
    train_df = pd.read_csv(data_cfg["train_path"])
    test_df = pd.read_csv(data_cfg["test_path"])
    target = data_cfg["target_col"]

    X_train, y_train = train_df.drop(columns=[target]), train_df[target]
    X_test, y_test = test_df.drop(columns=[target]), test_df[target]

    # Dictionnaire des modèles candidats à comparer
    candidates = {
        "RandomForest": RandomForestClassifier(**cfg["models"]["random_forest"]),
        "GradientBoosting": GradientBoostingClassifier(**cfg["models"]["gradient_boosting"]),
    }

    best_f1 = -1.0
    best_run_id = None
    best_model_name = None

    Path("artifacts").mkdir(exist_ok=True)

    # 3. Boucle d'expérimentation tracée par MLflow
    for model_name, model in candidates.items():
        with mlflow.start_run(run_name=f"train_{model_name}") as run:
            print(f"\n--- Entraînement : {model_name} ---")
            model.fit(X_train, y_train)

            # Évaluation
            metrics = evaluate_model(model, X_test, y_test)
            print(f"Métriques : {metrics}")

            # Enregistrement des paramètres et métriques dans MLflow
            mlflow.log_param("model_type", model_name)
            mlflow.log_params(model.get_params())
            mlflow.log_metrics(metrics)

            # Génération et envoi de la matrice de confusion (artefact visuel)
            cm_path = f"artifacts/cm_{model_name}.png"
            save_confusion_matrix(model, X_test, y_test, cm_path)
            mlflow.log_artifact(cm_path)

            # Sauvegarde sécurisée du modèle (skops) dans le run MLflow
            mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                input_example=X_train.iloc[:3].astype(float),
                skops_trusted_types=["sklearn.tree._tree.Tree"],
            )

            if metrics["f1_score"] > best_f1:
                best_f1 = metrics["f1_score"]
                best_run_id = run.info.run_id
                best_model_name = model_name

    # 4. Quality Gate & Enregistrement dans le Model Registry
    min_f1 = cfg["quality_gate"]["min_f1_score"]
    print(f"\nMeilleur modèle : {best_model_name} (F1-Score = {best_f1})")

    if best_f1 < min_f1:
        raise SystemExit(f"[QUALITY GATE ÉCHOUÉ] F1 ({best_f1}) < seuil requis ({min_f1})")

    model_uri = f"runs:/{best_run_id}/model"
    reg_name = mlflow_cfg["registered_model_name"]
    registered_model = mlflow.register_model(model_uri=model_uri, name=reg_name)

    # Attribution de l'alias "champion" (standard MLflow moderne) pour l'API
    client = MlflowClient()
    client.set_registered_model_alias(
        name=reg_name,
        alias="champion",
        version=registered_model.version,
    )
    print(f"[MODEL REGISTRY OK] '{reg_name}' v{registered_model.version} promu avec l'alias '@champion' !")


if __name__ == "__main__":
    run_training()