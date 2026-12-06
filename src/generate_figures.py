"""Generates publication-ready EDA, ROC/PR, and feature importance charts."""
import os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, precision_recall_curve, auc, roc_curve


def build_all_figures(data_path: str = "data/processed/features_engineered.csv", out_dir: str = "reports/figures") -> None:
    os.makedirs(out_dir, exist_ok=True)
    plt.style.use("seaborn-v0_8-whitegrid")
    df = pd.read_csv(data_path)

    # Figure 1: EDA Churn Drivers
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    churn_by_contract = df.groupby("contract_type")["churn"].mean().reindex(["Month-to-Month", "One-Year", "Two-Year"]) * 100
    bars = axes[0].bar(churn_by_contract.index, churn_by_contract.values, color=["#c0392b", "#2980b9", "#27ae60"], width=0.55)
    axes[0].set_title("Churn Rate by Contract Structure (%)", fontsize=12, fontweight="bold")
    axes[0].set_ylabel("Observed Churn Rate (%)")
    axes[0].set_ylim(0, max(churn_by_contract.values) * 1.2)
    for bar in bars:
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3, f"{bar.get_height():.1f}%", ha="center", fontweight="bold")

    sns.kdeplot(data=df[df["churn"] == 0], x="seat_utilization_pct", label="Retained (Churn=0)", ax=axes[1], fill=True, color="#2980b9", alpha=0.4)
    sns.kdeplot(data=df[df["churn"] == 1], x="seat_utilization_pct", label="Churned (Churn=1)", ax=axes[1], fill=True, color="#c0392b", alpha=0.4)
    axes[1].set_title("Seat Utilization Density by Retention Outcome", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Seat Utilization Ratio")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig1_eda_churn_drivers.png", dpi=300)
    plt.close()

    # Train models for ROC/PR & Feature Importance
    X = df.drop(columns=["customer_id", "churn"])
    y = df["churn"]
    cat_cols = ["contract_type", "plan_tier"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(drop="first", sparse_output=False), cat_cols),
    ])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=5, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=200, learning_rate=0.06, max_depth=4, random_state=42),
    }

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = ["#7f8c8d", "#2980b9", "#16a085"]
    gbdt_pipe = None
    gbdt_pred = None

    for (name, clf), col in zip(models.items(), colors):
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = pipe.predict(X_test)
        if name == "Gradient Boosting":
            gbdt_pipe = pipe
            gbdt_pred = y_pred
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_test, y_prob):.3f})", lw=2, color=col)
        axes[1].plot(rec, prec, label=f"{name} (PR-AUC = {auc(rec, prec):.3f})", lw=2, color=col)

    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title("Receiver Operating Characteristic (ROC) Curves", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right", fontsize=8.5)

    axes[1].axhline(y_test.mean(), color="k", linestyle="--", lw=1, label=f"Baseline ({y_test.mean():.2f})")
    axes[1].set_title("Precision-Recall Curves (Test Set)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right", fontsize=8.5)
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig2_model_roc_pr.png", dpi=300)
    plt.close()

    # Figure 3: Feature Importances & Confusion Matrix
    ohe_features = list(gbdt_pipe.named_steps["prep"].named_transformers_["cat"].get_feature_names_out(cat_cols))
    feat_imp = pd.Series(gbdt_pipe.named_steps["clf"].feature_importances_, index=num_cols + ohe_features).sort_values(ascending=True).tail(10)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    feat_imp.plot(kind="barh", ax=axes[0], color="#2c3e50")
    axes[0].set_title("Top 10 Predictive Features (GBDT Gain)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Relative Feature Importance")

    cm = confusion_matrix(y_test, gbdt_pred)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[1],
        xticklabels=["Predicted Retain", "Predicted Churn"],
        yticklabels=["Actual Retain", "Actual Churn"],
    )
    axes[1].set_title("GBDT Confusion Matrix (Hold-out N=1,000)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/fig3_feature_importance_cm.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    build_all_figures()
    print("Generated figures in reports/figures/")
