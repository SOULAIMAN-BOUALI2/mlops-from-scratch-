# Credit Risk Scoring — Pipeline MLOps End-to-End

Pipeline **MLOps complet conçu *from scratch*** pour la prédiction de défaut de paiement (risque crédit), couvrant l'intégralité du cycle de vie d'un modèle de Machine Learning en production : préparation reproductible des données, suivi d'expériences, registre de modèles avec *Quality Gate*, déploiement en API REST, surveillance du *Data Drift*, tests automatisés et conteneurisation.

---

## Architecture du Pipeline

```text
[config.yaml] ──► [src/data_prep.py] ──► [data/train.csv & test.csv]
                                                   │
                                                   ▼
[MLflow Registry (@champion)] ◄── [Quality Gate] ◄── [src/train.py (RF vs GBDT)]
        │
        ▼
[src/api.py (FastAPI + Pydantic)] ──► [logs/predictions.csv]
        │                                      │
        ▼                                      ▼
  [Docker Container]             [src/monitor_drift.py (Evidently AI)]
                                               │
                                               ▼
                                 [reports/data_drift_report.html]
```

---

## Stack Technique

* **Machine Learning & Data :** Python 3.12, Scikit-Learn, Pandas, NumPy, PyYAML
* **Experiment Tracking & Model Registry :** MLflow (sérialisation sécurisée `skops`, promotion par alias `@champion`)
* **Model Serving & Validation :** FastAPI, Uvicorn, Pydantic
* **Observabilité & Data Drift :** Evidently AI
* **Qualité & Déploiement :** Pytest, Docker

---

## Structure du Projet

```text
mlops-from-scratch/
├── config.yaml                 # Hyperparamètres, chemins et seuils (Source unique de vérité)
├── requirements.txt            # Dépendances Python du projet
├── Dockerfile                  # Conteneurisation de l'API de prédiction
├── data/                       # Jeux de données générés (credit_data.csv, train.csv, test.csv)
├── src/
│   ├── data_prep.py            # Génération, feature engineering et split stratifié
│   ├── train.py                # Entraînement multi-modèles, tracking MLflow & Quality Gate
│   ├── api.py                  # API REST FastAPI connectée dynamiquement à @champion
│   └── monitor_drift.py        # Détection statistique de Data Drift (rapport HTML)
├── tests/
│   └── test_mlops.py           # Tests automatisés CI (intégrité des données et endpoints API)
├── logs/                       # Journalisation des prédictions de production (predictions.csv)
└── reports/                    # Rapports visuels Evidently AI (data_drift_report.html)
```

---

## Installation & Démarrage Rapide

### 1. Cloner le dépôt et installer les dépendances

```bash
git clone [https://github.com/](https://github.com/)<ton-username>/mlops-from-scratch.git
cd mlops-from-scratch
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Préparation reproductible des données

Génère le jeu de données métier (`credit_data.csv`), calcule le ratio d'endettement (`debt_to_income`) et produit les splits stratifiés `train.csv` et `test.csv` :

```bash
python3 src/data_prep.py
```

### 3. Entraînement, Tracking & Promotion dans MLflow

Lance le serveur MLflow dans un premier terminal :

```bash
mlflow server --host 127.0.0.1 --port 5000
```

Dans un second terminal, exécute l'entraînement comparatif (`RandomForest` vs `GradientBoosting`). Le meilleur modèle dépassant le seuil `min_f1_score` défini dans `config.yaml` est automatiquement enregistré et promu sous l'alias **`@champion`** :

```bash
python3 src/train.py
```

*Interface MLflow disponible sur : `http://127.0.0.1:5000`*

### 4. Déploiement de l'API REST (Serving)

Démarre le microservice FastAPI qui charge dynamiquement `models:/CreditRiskClassifier@champion` :

```bash
uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```

*Documentation interactive Swagger UI : `http://127.0.0.1:8000/docs`*

**Exemple de requête `POST /predict` :**

```bash
curl -X POST "[http://127.0.0.1:8000/predict](http://127.0.0.1:8000/predict)" \
  -H "Content-Type: application/json" \
  -d '{
    "age": 35,
    "annual_income": 65000,
    "loan_amount": 10000,
    "late_payments": 0
  }'
```

### 5. Détection de Data Drift (Monitoring)

Compare la distribution des données d'entraînement avec le trafic de production et génère un rapport statistique interactif :

```bash
python3 src/monitor_drift.py
```

Ouvre ensuite le rapport généré dans `reports/data_drift_report.html`.

---

## Tests Automatisés & Docker

### Exécuter la suite de tests (CI Quality Gate)

```bash
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python3 -m pytest -v
```

### Construire et lancer le conteneur Docker

```bash
docker build -t credit-risk-mlops-api:v1 .
docker run --rm --network="host" credit-risk-mlops-api:v1
```

---

## Bonnes Pratiques MLOps Implémentées

* **Prévention du Training-Serving Skew :** Le calcul de `debt_to_income` est encapsulé de manière identique dans `data_prep.py` et dans l'endpoint `/predict` de `api.py`.
* **Découplage Modèle / Code :** L'API n'embarque aucun fichier binaire statique ; elle résout dynamiquement l'alias `@champion` depuis le registre MLflow.
* **Sécurité & Validation :** Sérialisation `skops` avec liste blanche de types (`sklearn.tree._tree.Tree`) et validation stricte des schémas d'entrée via Pydantic.
* **Boucle de Ré-entraînement Continu (CT) :** Journalisation systématique des prédictions en production pour alimenter l'audit statistique Evidently AI.