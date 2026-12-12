# FraudGuard AI — Feature Engineering Report

This report records the Phase 3 checkpoint. See the [current project workflow](../../README.md#project-workflow) for later phases.

## Overview

Phase 3 focuses on generating reusable, memory-efficient and temporally consistent features for financial fraud detection using the PaySim dataset.

## Dataset Summary

| Metric | Value |
|---|---:|
| Total transactions | 6,362,620 |
| Legitimate transactions | 6,354,407 |
| Fraudulent transactions | 8,213 |
| Engineered features | 40 |
| Master dataset columns | 45 |
| In-memory dataset size | Approximately 1,074 MiB |

## Feature Engineering Architecture

| Feature group | Number of features |
|---|---:|
| Financial features | 9 |
| Account-based features | 7 |
| Cyclical time features | 8 |
| Historical receiver features | 16 |
| Total | 40 |

## Model Configurations

- Baseline: 3 original transaction predictors.
- Enhanced: 37 original and engineered predictors.
- Ablation: 30 predictors, excluding sender-balance-derived features.

## Leakage Prevention

Historical transaction features use information from strictly earlier simulated hours. Transactions within the same hour do not contribute to one another's historical features.

Post-transaction balances, raw account identifiers, fraud labels and existing fraud flags are excluded from model predictors.

Learned preprocessing parameters will be fitted only on training data after chronological dataset splitting.

## Preprocessing

Reusable Scikit-learn pipelines support:

- One-hot categorical encoding.
- Median imputation.
- Standard and robust scaling.
- Explicit missing-value indicators.
- Native missing-value handling for XGBoost.
- Dense float32 model inputs.
- Joblib serialization.

## Dataset Storage

The processed dataset uses Apache Parquet with Zstandard compression. Selective column loading and chronological filtering are supported through a reusable dataset loader.

Generated datasets are excluded from Git version control.

## Validation

The feature engineering system includes automated tests covering feature calculations, historical relationships, preprocessing, schema validation, missingness semantics and dataset integrity.

The dataset manifest records the schema, storage information and SHA-256 checksum.

## Limitations

PaySim is a simulated financial transaction dataset. Strong predictive relationships may reflect simulator-specific behaviour rather than generalizable real-world fraud patterns.

Receiver history is limited to transactions observed within the dataset. The project does not assume access to device information, geographic information or complete historical banking records.

Exploratory analysis has inspected the complete dataset, so future chronological evaluation is not a completely untouched external test.

Real-world generalization and concept drift detection performance remain to be evaluated.

## Next Phase

Chronological dataset splitting, training-only preprocessing and preparation for baseline machine learning experiments.