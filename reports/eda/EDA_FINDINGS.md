# FraudGuard AI — Exploratory Data Analysis Report

This report records the Phase 2 checkpoint. See the [current project workflow](../../README.md#project-workflow) for later phases.

## 1. Project Objective

Develop a production-oriented financial fraud detection system that supports pre-transaction risk prediction, drift monitoring, automated retraining and model performance evaluation.

## 2. Dataset Overview

The project uses the PaySim synthetic financial transaction dataset.

- Total transactions: 6,362,620
- Original columns: 11
- Legitimate transactions: 6,354,407
- Fraudulent transactions: 8,213
- Fraud prevalence: 0.1291%
- Class imbalance ratio: 773.70:1
- Simulation duration: 743 hourly steps

## 3. Data Quality

No missing values, exact duplicate records, negative financial values or infinite financial values were identified.

However, unusual balance relationships and zero-value transactions were observed. These records were retained because they may contain meaningful fraud-related information or reflect the simulation mechanism.

## 4. Key Analytical Findings

### Class Imbalance

An always-legitimate classifier achieves approximately 99.87% accuracy while detecting no fraud. Accuracy is therefore insufficient as the primary evaluation metric.

### Financial Distributions

Transaction amounts exhibit extreme positive skewness. Logarithmic transformation reduces skewness substantially.

Approximately 46.93% of fraudulent transactions are classified as amount outliers using the IQR method. Blind outlier removal would eliminate valuable fraudulent examples.

### Transaction Risk

All observed fraudulent transactions belong to TRANSFER and CASH_OUT categories.

TRANSFER has the highest observed fraud probability, while both categories contribute approximately equal shares of fraudulent transaction value.

### Existing Fraud Detection Rule

The existing PaySim rule detects only 16 of 8,213 fraudulent transactions, achieving 100% precision but approximately 0.1948% recall.

### Full Balance Transfer Pattern

Approximately 97.63% of fraudulent transactions attempt to transfer the entire recorded initial sender balance.

This feature has approximately 0.99 Pearson correlation with fraud. Its near-perfect predictive performance may reflect a simulation-specific shortcut and requires robustness testing.

### Account Behaviour

Receiver accounts repeat substantially more frequently than sender accounts. Receiver-side historical transaction velocity features are therefore promising candidates for feature engineering.

### Temporal Distribution Changes

Fraud prevalence increases significantly during the late simulation period, largely because legitimate transaction volume decreases.

Changes in transaction type distributions and financial statistics provide evidence of input distribution changes. These observations alone do not establish concept drift.

The final simulation day contains only fraudulent transactions and will be investigated separately during evaluation.

## 5. Data Leakage Prevention

The initial model will perform pre-transaction fraud prediction.

Post-transaction balances will be excluded. Raw account identifiers will be used only to derive meaningful historical features.

Historical features must use information available before the current transaction. Because exact within-hour ordering is not established, the initial implementation will use strictly earlier simulation hours.

Preprocessing parameters will be fitted using training data only.

## 6. Modelling Strategy

- Chronological training, validation and testing.
- Logistic Regression and tree-based baseline models.
- Cost-sensitive XGBoost.
- Precision, recall, F1-score, PR-AUC, ROC-AUC and KS-statistic evaluation.
- Threshold optimisation using validation data.
- Feature ablation and robustness experiments.
- Input drift monitoring using PSI.
- Controlled concept drift simulation.
- Automated retraining and champion-challenger evaluation.

## 7. Dataset Limitations

PaySim is a synthetic dataset and may not represent real-world financial fraud behaviour.

Device and geographical information are unavailable. Sender accounts rarely repeat, limiting sender-side historical features.

Some predictive relationships may reflect the simulator's fraud generation process rather than generalisable financial behaviour.

The complete dataset was inspected during EDA. Consequently, subsequent chronological holdout results must be interpreted with awareness of exploratory feature selection.

## 8. Conclusion

The exploratory analysis establishes a foundation for feature engineering, chronological model evaluation and drift monitoring.

The next phase will develop reusable preprocessing and feature engineering modules while maintaining prediction-time constraints and investigating model robustness.