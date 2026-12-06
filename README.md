# Enterprise SaaS Revenue Retention & Predictive Churn Modeling

**Author:** Prathamesh Jawale (PRN: RBT24CS060)  
**Domain:** Predictive Analytics, Customer Telemetry & Revenue Operations  

## Overview
End-to-end machine learning research capstone investigating behavioral, contractual, and support-friction determinants of subscription churn across 5,000 B2B SaaS accounts ($2.91M aggregate MRR).

## Repository Architecture
```text
Enterprise-Churn-Forecasting-Capstone/
├── data/
│   ├── raw/saas_customer_telemetry.csv
│   └── processed/features_engineered.csv
├── src/
│   ├── data_pipeline.py       # Synthetic dataset generation, validation & feature engineering
│   ├── train_evaluate.py      # Stratified CV, model comparison & metric export
│   ├── roi_simulation.py      # Cost-sensitive threshold optimization & retention ROI
│   └── generate_figures.py    # Publication-ready visualization generator
├── notebooks/
│   └── 01_exploratory_and_modeling.ipynb
├── reports/
│   ├── model_metrics.json
│   ├── roi_threshold_analysis.csv
│   └── figures/
├── tests/
│   └── test_pipeline.py
├── .gitignore
├── requirements.txt
└── README.md
```

## Quickstart
```bash
pip install -r requirements.txt
python src/data_pipeline.py
python src/train_evaluate.py
python src/roi_simulation.py
python src/generate_figures.py
pytest tests/
```
