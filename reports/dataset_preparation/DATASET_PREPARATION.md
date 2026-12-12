# FraudGuard AI — Dataset Preparation

This report records the Phase 4 checkpoint. See the [current project workflow](../../README.md#project-workflow) for later phases.

## 1. Objective

Prepare a reproducible, chronological and leakage-aware machine learning dataset for financial fraud detection using PaySim.

The prediction objective is to identify potentially fraudulent transactions before transaction approval.

## 2. Dataset Summary

| Property | Value |
|---|---:|
| Total transactions | 6,362,620 |
| Legitimate transactions | 6,354,407 |
| Fraudulent transactions | 8,213 |
| Original columns | 11 |
| Engineered features | 40 |
| Master dataset columns | 45 |
| Overall fraud prevalence | 0.1291% |
| Simulation hours | 743 |

## 3. Chronological Splitting Strategy

The selected strategy is Time_60_20_20, based on elapsed simulation time rather than transaction counts.

| Partition | Simulation Steps | Transactions | Fraud Cases | Fraud Rate |
|---|---|---:|---:|---:|
| Training | 1–445 | 6,010,937 | 5,007 | 0.0833% |
| Validation | 446–594 | 228,103 | 1,552 | 0.6804% |
| Testing | 595–743 | 123,580 | 1,654 | 1.3384% |

Chronological splitting prevents future transactions from entering the training partition.

The validation fraud prevalence is approximately 8.17 times the training prevalence, while the testing prevalence is approximately 16.07 times the training prevalence.

Changing fraud prevalence alone does not establish concept drift.

## 4. Feature Configurations

Three experimental feature configurations are maintained:

- Baseline: Three raw predictors.
- Enhanced: 37 approved raw and engineered predictors.
- Ablation: 30 predictors after removing sender-balance-related features.

The ablation configuration helps investigate dependence on strong simulation-specific sender-balance patterns.

## 5. Class Imbalance

Class weights are calculated exclusively from training labels.

| Parameter | Value |
|---|---:|
| Training legitimate transactions | 6,005,930 |
| Training fraudulent transactions | 5,007 |
| Legitimate-to-fraud ratio | 1199.5067:1 |
| Balanced legitimate class weight | 0.500417 |
| Balanced fraud class weight | 600.253345 |
| Initial XGBoost scale_pos_weight | 1199.506691 |

Validation and testing partitions retain their original class distributions.

## 6. Preprocessing Strategy

Logistic Regression uses one-hot encoding, median imputation, numerical scaling and applicable missing-value indicators.

Random Forest uses one-hot encoding, median imputation and applicable missing-value indicators without numerical scaling.

XGBoost uses one-hot encoding and native numerical missing-value handling without numerical scaling.

All transformed matrices use float32.

| Configuration | Raw Features | Logistic Regression | Random Forest | XGBoost |
|---|---:|---:|---:|---:|
| Baseline | 3 | 7 | 7 | 7 |
| Enhanced | 37 | 52 | 52 | 41 |
| Ablation | 30 | 43 | 43 | 34 |

Preprocessing pipelines are fitted exclusively on training observations. Validation and testing observations are transformed without refitting.

## 7. Preprocessing Performance

| Configuration | Algorithm | Training Matrix MiB | Execution Seconds |
|---|---|---:|---:|
| Baseline | Logistic Regression | 160.51 | 4.08 |
| Baseline | Random Forest | 160.51 | 4.06 |
| Baseline | XGBoost | 160.51 | 1.51 |
| Enhanced | Logistic Regression | 1192.36 | 30.86 |
| Enhanced | Random Forest | 1192.36 | 29.28 |
| Enhanced | XGBoost | 940.13 | 3.00 |
| Ablation | Logistic Regression | 985.99 | 26.28 |
| Ablation | Random Forest | 985.99 | 22.94 |
| Ablation | XGBoost | 779.62 | 3.72 |

These measurements describe preprocessing performance, not machine learning training performance.

## 8. Leakage Prevention and Integrity

Implemented protections include:

- Approved predictor allowlist.
- Target and post-transaction predictor exclusions.
- Strict chronological partition boundaries.
- Historical features based on earlier simulation hours.
- Training-only preprocessing.
- Training-only class weighting.
- Exact Parquet partition comparisons.
- Integer range validation before narrowing data types.
- Float32 overflow protection.
- Validation-only model and threshold selection policy.

All nine implemented leakage audit checks passed.

All nine model-specific dataset partitions passed exact predictor integrity validation.

All 27 preprocessing combinations passed validation.

## 9. Reproducibility

Nine fitted preprocessing pipelines are serialized using Joblib.

Their combined storage size is approximately 18.15 KiB.

Reproducibility metadata includes:

- Dataset SHA-256 fingerprints.
- Chronological split manifest.
- Feature configurations.
- Class weighting parameters.
- Preprocessing artifact checksums.
- Software environment versions.
- Master experiment manifest.

Large datasets and generated binary artifacts are excluded from Git.

## 10. Automated Testing

At the completion of artifact preparation:

- Total automated tests: 310.
- Passed: 310.
- Failed: 0.
- Observed execution time: 2.85 seconds.

## 11. Limitations

PaySim is a simulated financial dataset and does not establish real-world generalization.

Strong simulation-specific fraud patterns exist, particularly in sender-balance-related features.

The complete dataset was inspected during exploratory analysis, and aggregate fraud counts informed split selection. The test partition is therefore not a completely untouched external holdout.

Device and geographic information are unavailable.

Changing fraud prevalence does not independently establish concept drift.

Passing the implemented integrity checks does not guarantee the absence of every possible source of leakage.

## 12. Next Phase

Phase 5 will implement baseline machine learning models, including Dummy Classifier, Logistic Regression and Random Forest.

Model selection will use validation performance, with test evaluation reserved for the frozen experimental configuration.