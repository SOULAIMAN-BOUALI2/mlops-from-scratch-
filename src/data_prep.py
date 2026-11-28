import yaml
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split


def load_config(config_path: str = "config.yaml") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def generate_and_prepare_data(cfg: dict):
    data_cfg = cfg["data"]
    rng = np.random.default_rng(data_cfg["random_state"])
    n_samples = 2000

    # 1. Génération de features réalistes
    age = rng.integers(21, 68, size=n_samples)
    annual_income = rng.normal(48000, 15000, size=n_samples).clip(15000, 150000)
    loan_amount = rng.normal(18000, 8000, size=n_samples).clip(2000, 60000)
    late_payments = rng.poisson(0.6, size=n_samples)

    # Feature engineering : ratio dette / revenu
    debt_to_income = np.round(loan_amount / annual_income, 4)

    # 2. Cible métier (risque de défaut : 0 = sain, 1 = défaut)
    risk_score = (
        2.5 * debt_to_income
        + 0.45 * late_payments
        - 0.015 * (age - 20)
        + rng.normal(0, 0.25, size=n_samples)
    )
    target = (risk_score > 1.05).astype(int)

    df = pd.DataFrame({
        "age": age,
        "annual_income": np.round(annual_income, 2),
        "loan_amount": np.round(loan_amount, 2),
        "late_payments": late_payments,
        "debt_to_income": debt_to_income,
        data_cfg["target_col"]: target,
    })

    Path("data").mkdir(exist_ok=True)
    df.to_csv(data_cfg["raw_path"], index=False)

    # 3. Split stratifié (garantit la même proportion de défauts dans train et test)
    train_df, test_df = train_test_split(
        df,
        test_size=data_cfg["test_size"],
        random_state=data_cfg["random_state"],
        stratify=df[data_cfg["target_col"]],
    )

    train_df.to_csv(data_cfg["train_path"], index=False)
    test_df.to_csv(data_cfg["test_path"], index=False)

    print(f"[DATA PREP OK] Total: {len(df)} lignes | Train: {len(train_df)} | Test: {len(test_df)}")
    print(f"[DATA PREP OK] Taux de défaut (cible=1) : {df[data_cfg['target_col']].mean()*100:.1f}%")


if __name__ == "__main__":
    config = load_config()
    generate_and_prepare_data(config)