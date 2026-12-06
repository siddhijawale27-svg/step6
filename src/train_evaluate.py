"""Model training, 5-fold stratified cross-validation, and hold-out evaluation."""
import json
import os
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, f1_score, accuracy_score


def run_benchmark(data_path: str = "data/processed/features_engineered.csv") -> dict:
    df = pd.read_csv(data_path)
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

    models = {
        "Logistic Regression (L2 Baseline)": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest Classifier": RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=5, random_state=42
        ),
        "Gradient Boosted Decision Trees": GradientBoostingClassifier(
            n_estimators=200, learning_rate=0.06, max_depth=4, random_state=42
        ),
    }

    summary = {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = pipe.predict(X_test)
        prec, rec, _ = precision_recall_curve(y_test, y_prob)

        summary[name] = {
            "cv_roc_auc_mean": round(float(cv_scores.mean()), 4),
            "cv_roc_auc_std": round(float(cv_scores.std()), 4),
            "test_roc_auc": round(float(roc_auc_score(y_test, y_prob)), 4),
            "test_pr_auc": round(float(auc(rec, prec)), 4),
            "test_f1": round(float(f1_score(y_test, y_pred)), 4),
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        }

    os.makedirs("reports", exist_ok=True)
    with open("reports/model_metrics.json", "w") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    res = run_benchmark()
    print(json.dumps(res, indent=2))
