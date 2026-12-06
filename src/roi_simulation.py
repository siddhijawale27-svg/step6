"""Economic decision threshold optimization for Customer Success interventions."""
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import GradientBoostingClassifier


def compute_net_retention_value(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    mrr: np.ndarray,
    intervention_cost: float = 120.0,
    save_rate: float = 0.35,
    horizon_months: int = 12,
) -> pd.DataFrame:
    rows = []
    for thresh in np.linspace(0.15, 0.75, 13):
        targeted = y_prob >= thresh
        true_positives = targeted & (y_true == 1)
        saved_arr = (mrr[true_positives] * horizon_months * save_rate).sum()
        program_cost = targeted.sum() * intervention_cost
        net_gain = saved_arr - program_cost
        rows.append({
            "threshold": round(float(thresh), 2),
            "accounts_targeted": int(targeted.sum()),
            "true_churners_caught": int(true_positives.sum()),
            "gross_arr_saved": round(float(saved_arr), 2),
            "intervention_cost": round(float(program_cost), 2),
            "net_economic_gain": round(float(net_gain), 2),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = pd.read_csv("data/processed/features_engineered.csv")
    X = df.drop(columns=["customer_id", "churn"])
    y = df["churn"]

    cat_cols = ["contract_type", "plan_tier"]
    num_cols = [c for c in X.columns if c not in cat_cols]
    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(drop="first", sparse_output=False), cat_cols),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    pipe = Pipeline([
        ("prep", preprocessor),
        ("clf", GradientBoostingClassifier(n_estimators=200, learning_rate=0.06, max_depth=4, random_state=42)),
    ])
    pipe.fit(X_train, y_train)
    probs = pipe.predict_proba(X_test)[:, 1]

    roi_df = compute_net_retention_value(
        y_test.values, probs, X_test["monthly_recurring_revenue"].values
    )
    os.makedirs("reports", exist_ok=True)
    roi_df.to_csv("reports/roi_threshold_analysis.csv", index=False)
    print(roi_df.to_string(index=False))
