"""Data generation, schema validation, and behavioral feature engineering."""
import os
import numpy as np
import pandas as pd


def generate_synthetic_telemetry(raw_path: str, n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generates reproducible B2B SaaS account telemetry and churn labels."""
    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    np.random.seed(seed)

    customer_ids = [f"CUST-{10000 + i}" for i in range(n_samples)]
    tenure_months = np.random.exponential(scale=24, size=n_samples).clip(1, 72).astype(int)
    contract_type = np.random.choice(["Month-to-Month", "One-Year", "Two-Year"], size=n_samples, p=[0.48, 0.30, 0.22])
    plan_tier = np.random.choice(["Starter", "Growth", "Enterprise"], size=n_samples, p=[0.40, 0.42, 0.18])

    base_mrr = np.where(plan_tier == "Starter", 149, np.where(plan_tier == "Growth", 499, 1850))
    monthly_recurring_revenue = (base_mrr * np.random.normal(1.0, 0.12, n_samples)).clip(99, 3500).round(2)
    total_revenue = (monthly_recurring_revenue * tenure_months * np.random.normal(0.98, 0.05, n_samples)).round(2)

    active_seats = np.where(
        plan_tier == "Starter",
        np.random.randint(2, 10, n_samples),
        np.where(plan_tier == "Growth", np.random.randint(10, 45, n_samples), np.random.randint(45, 250, n_samples)),
    )
    seat_utilization_pct = np.random.beta(a=5, b=2, size=n_samples).round(3)
    weekly_active_days = np.random.binomial(n=7, p=seat_utilization_pct)
    api_calls_30d = (active_seats * seat_utilization_pct * np.random.gamma(shape=4, scale=120, size=n_samples)).astype(int)
    feature_adoption_score = (seat_utilization_pct * 65 + np.random.normal(20, 10, n_samples)).clip(5, 100).round(1)

    support_tickets_90d = np.random.poisson(lam=1.8, size=n_samples)
    avg_resolution_hours = np.where(
        support_tickets_90d > 0, np.random.gamma(shape=2.2, scale=8.0, size=n_samples), 0
    ).round(1)
    nps_score = np.random.normal(loc=7.2, scale=2.1, size=n_samples).clip(0, 10).round(0).astype(int)
    payment_failures_12m = np.random.choice([0, 1, 2, 3], size=n_samples, p=[0.78, 0.14, 0.05, 0.03])
    executive_sponsor_assigned = np.where(
        plan_tier == "Enterprise",
        np.random.choice([0, 1], n_samples, p=[0.15, 0.85]),
        np.random.choice([0, 1], n_samples, p=[0.75, 0.25]),
    )

    logit = (
        -1.4
        + np.where(contract_type == "Month-to-Month", 1.25, np.where(contract_type == "One-Year", -0.25, -1.10))
        - 0.032 * tenure_months
        - 2.15 * seat_utilization_pct
        - 0.018 * feature_adoption_score
        + 0.26 * support_tickets_90d
        + 0.015 * avg_resolution_hours
        - 0.18 * (nps_score - 5)
        + 0.68 * payment_failures_12m
        - 0.55 * executive_sponsor_assigned
        + 0.35 * ((contract_type == "Month-to-Month") & (seat_utilization_pct < 0.45)).astype(float)
        + np.random.normal(0, 0.35, n_samples)
    )
    prob_churn = 1 / (1 + np.exp(-logit))
    churn = (np.random.rand(n_samples) < prob_churn).astype(int)

    df = pd.DataFrame({
        "customer_id": customer_ids,
        "tenure_months": tenure_months,
        "contract_type": contract_type,
        "plan_tier": plan_tier,
        "monthly_recurring_revenue": monthly_recurring_revenue,
        "total_revenue": total_revenue,
        "active_seats": active_seats,
        "seat_utilization_pct": seat_utilization_pct,
        "weekly_active_days": weekly_active_days,
        "api_calls_30d": api_calls_30d,
        "feature_adoption_score": feature_adoption_score,
        "support_tickets_90d": support_tickets_90d,
        "avg_resolution_hours": avg_resolution_hours,
        "nps_score": nps_score,
        "payment_failures_12m": payment_failures_12m,
        "executive_sponsor_assigned": executive_sponsor_assigned,
        "churn": churn,
    })
    df.to_csv(raw_path, index=False)
    return df


def load_and_engineer_features(raw_path: str, output_path: str) -> pd.DataFrame:
    """Computes domain interaction features for churn modeling."""
    if not os.path.exists(raw_path):
        generate_synthetic_telemetry(raw_path)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df = pd.read_csv(raw_path)
    df["revenue_per_seat"] = (df["monthly_recurring_revenue"] / df["active_seats"]).round(2)
    df["engagement_velocity"] = (df["seat_utilization_pct"] * df["weekly_active_days"] / 7.0).round(4)
    df["support_friction_index"] = (df["support_tickets_90d"] * np.log1p(df["avg_resolution_hours"])).round(3)
    df.to_csv(output_path, index=False)
    return df


if __name__ == "__main__":
    load_and_engineer_features(
        "data/raw/saas_customer_telemetry.csv",
        "data/processed/features_engineered.csv",
    )
    print("Pipeline complete: processed dataset written to data/processed/features_engineered.csv")
