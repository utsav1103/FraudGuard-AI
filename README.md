# FraudGuard AI

### Adaptive Financial Fraud Detection System with Drift Monitoring

## Project Overview

FraudGuard AI is an end-to-end machine learning project designed to detect fraudulent financial transactions and monitor changes in transaction patterns over time.

The system aims to identify model degradation, detect data drift, and support automated model retraining.

## Planned Features

- Financial transaction preprocessing and feature engineering
- Imbalanced classification
- Logistic Regression and Random Forest baseline models
- Cost-sensitive XGBoost fraud detection
- SHAP-based model explainability
- Population Stability Index (PSI) for data drift detection
- Model performance monitoring
- Automated retraining
- Champion-challenger model evaluation
- Real-time transaction streaming
- REST API for fraud predictions
- Interactive monitoring dashboard

## Planned Technology Stack

| Component | Technology |
|---|---|
| Programming Language | Python 3.12 |
| Data Processing | NumPy, Pandas, PyArrow |
| Machine Learning | Scikit-learn, XGBoost |
| Explainability | SHAP |
| Experiment Tracking | MLflow |
| Streaming | Apache Kafka |
| Backend | FastAPI |
| Dashboard | Streamlit |
| Database | PostgreSQL |
| Deployment | Docker |
| Testing | Pytest |
| Version Control | Git and GitHub |

## Dataset

The project plans to use the PaySim synthetic financial transaction dataset.

Dataset: https://www.kaggle.com/datasets/ealaxi/paysim1

## Installation

Create and activate a Python 3.12 virtual environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements-lock.txt
```

## Project Status

Under active development.

- [x] Development environment setup
- [x] Dependency installation
- [x] Project directory structure
- [ ] Data exploration
- [ ] Feature engineering
- [ ] Baseline model development
- [ ] Advanced fraud detection model
- [ ] Drift detection
- [ ] Automated retraining
- [ ] API development
- [ ] Monitoring dashboard
- [ ] Deployment and testing


## Exploratory Data Analysis

EDA has been completed on approximately 6.36 million synthetic financial transactions from the PaySim dataset.

| Metric | Result |
|---|---:|
| Total transactions | 6,362,620 |
| Fraudulent transactions | 8,213 |
| Fraud prevalence | 0.1291% |
| Class imbalance | 773.70:1 |
| Existing fraud rule recall | 0.1948% |
| Full balance transfer rule recall | 97.63% |

### Major Findings

- Accuracy alone is misleading due to extreme class imbalance.
- Fraudulent transactions are disproportionately represented among high-value outliers.
- TRANSFER and CASH_OUT contain all observed fraudulent transactions.
- Full balance transfer behaviour is a strong but potentially simulation-specific predictive signal.
- Receiver-side historical features are more promising than sender-side velocity features.
- Significant temporal distribution changes motivate drift monitoring.
- Post-transaction features are excluded from the initial pre-approval prediction model.

### EDA Resources

- [Exploratory Analysis Notebook](notebooks/01_data_exploration.ipynb)
- [Detailed EDA Findings](reports/eda/EDA_FINDINGS.md)
- [Dataset Summary](reports/eda/dataset_summary.json)
- [Analytical Reports](reports/eda/)
- [Exploratory Visualisations](reports/eda/figures/)

### Project Status

- [x] Project environment and repository setup
- [x] Dataset acquisition and memory optimisation
- [x] Exploratory data analysis
- [ ] Feature engineering and preprocessing
- [ ] Baseline machine learning models
- [ ] Cost-sensitive XGBoost
- [ ] Model evaluation and threshold optimisation
- [ ] Explainable AI
- [ ] Drift detection and monitoring
- [ ] Automated retraining
- [ ] Experiment tracking
- [ ] Real-time streaming pipeline
- [ ] FastAPI inference service
- [ ] Monitoring dashboard
- [ ] Docker deployment and testing

## Phase 3 — Feature Engineering

The feature engineering module generates 40 financial, account-based, temporal and historical behavioural features across 6.36 million simulated financial transactions.

### Highlights

- Strictly historical receiver transaction velocity features.
- Lifetime, 1-hour and 24-hour transaction statistics.
- Cyclical time encoding.
- Leakage-aware feature selection.
- Baseline, enhanced and sender-balance ablation configurations.
- Model-specific Scikit-learn preprocessing pipelines.
- Memory-efficient float32 model inputs.
- Compressed Parquet dataset storage.
- Automated data quality and preprocessing tests.

### Documentation

- [Feature Engineering Report](reports/feature_engineering/FEATURE_ENGINEERING.md)
- [Dataset Manifest](reports/feature_engineering/dataset_manifest.json)
- [Final Feature Quality Report](reports/feature_engineering/final_feature_quality.csv)
- [Model Feature Sets](reports/feature_engineering/model_feature_sets.json)

### Project Status

Phase 1: Project setup — Completed

Phase 2: Exploratory data analysis — Completed

Phase 3: Feature engineering — Completed

Phase 4: Chronological dataset preparation — Next