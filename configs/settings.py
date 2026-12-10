"""
Central configuration for FraudGuard AI.
"""

from pathlib import Path


# Project directories

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"

PROCESSED_DATA_DIR = DATA_DIR / "processed"

REPORTS_DIR = PROJECT_ROOT / "reports"

MODELS_DIR = PROJECT_ROOT / "models"


# Dataset paths

RAW_DATA_PATH = RAW_DATA_DIR / "paysim.csv"

FEATURE_DATA_PATH = (
    PROCESSED_DATA_DIR / "paysim_features.parquet"
)


# Project settings

RANDOM_STATE = 42

TARGET_COLUMN = "isFraud"

TIME_COLUMN = "step"


# Memory-efficient data types

DTYPE_MAPPING = {
    "step": "int16",
    "type": "category",
    "amount": "float64",
    "nameOrig": "string",
    "oldbalanceOrg": "float64",
    "newbalanceOrig": "float64",
    "nameDest": "string",
    "oldbalanceDest": "float64",
    "newbalanceDest": "float64",
    "isFraud": "int8",
    "isFlaggedFraud": "int8"
}


# Expected dataset columns

EXPECTED_COLUMNS = list(DTYPE_MAPPING.keys())


# Features excluded from model inputs

EXCLUDED_MODEL_COLUMNS = [
    "newbalanceOrig",
    "newbalanceDest",
    "isFlaggedFraud",
    "nameOrig",
    "nameDest",
    "isFraud"
]


# Transaction categories

TRANSACTION_TYPES = [
    "CASH_IN",
    "CASH_OUT",
    "DEBIT",
    "PAYMENT",
    "TRANSFER"
]


# Outgoing transaction categories

OUTGOING_TYPES = [
    "TRANSFER",
    "CASH_OUT"
]


# Financial comparison tolerance

BALANCE_TOLERANCE = 0.01

# Raw transaction predictors

RAW_BASELINE_FEATURES = [
    "type",
    "amount",
    "oldbalanceOrg"
]


# Features excluded from initial model candidates

STRUCTURAL_EXCLUSIONS = [
    "sender_is_customer",
    "same_account",
    "receiver_is_customer",
    "receiver_balance_unavailable",
    "transaction_day",
    "transaction_hour"
]


# Features requiring sender balance information

SENDER_BALANCE_FEATURES = [
    "oldbalanceOrg",
    "log_sender_balance",
    "amount_balance_ratio",
    "full_balance_transfer",
    "amount_exceeds_balance",
    "zero_sender_balance",
    "expected_sender_balance"
]


# Metadata retained for chronological splitting

METADATA_COLUMNS = [
    "step",
    "transaction_day",
    "transaction_hour"
]

CATEGORICAL_FEATURES = [
    "type"
]

BINARY_FEATURES = [
    "full_balance_transfer",
    "amount_exceeds_balance",
    "zero_sender_balance",
    "zero_amount",
    "is_outgoing",
    "receiver_is_merchant",
    "zero_receiver_balance",
    "is_night",
    "is_morning",
    "is_afternoon",
    "is_evening",
    "is_new_receiver"
]

CYCLICAL_FEATURES = [
    "hour_sin",
    "hour_cos"
]

BOUNDED_RATIO_FEATURES = [
    "receiver_activity_concentration_1h",
    "receiver_activity_concentration_24h"
]

MISSING_INDICATOR_FEATURES = [
    "amount_balance_ratio",
    "expected_sender_balance",
    "log_receiver_balance",
    "receiver_previous_avg_amount",
    "receiver_amount_to_history_ratio",
    "receiver_amount_deviation",
    "receiver_avg_amount_1h",
    "receiver_avg_amount_24h",
    "receiver_hours_since_last_txn",
    "receiver_activity_concentration_1h",
    "receiver_activity_concentration_24h"
]

MASTER_RAW_COLUMNS = [
    "step",
    "type",
    "amount",
    "oldbalanceOrg",
    "isFraud"
]

EXPECTED_ENGINEERED_FEATURE_COUNT = 40

EXPECTED_MASTER_COLUMN_COUNT = 45

PROHIBITED_MASTER_COLUMNS = [
    "nameOrig",
    "nameDest",
    "newbalanceOrig",
    "newbalanceDest",
    "isFlaggedFraud"
]

NON_PREDICTOR_COLUMNS = [
    "step",
    "transaction_day",
    "transaction_hour",
    "isFraud"
]

# Chronological dataset splitting

SPLIT_STRATEGY = "Time_60_20_20"

TRAIN_END_STEP = 445

VALIDATION_END_STEP = 594

EXPECTED_MIN_STEP = 1

EXPECTED_MAX_STEP = 743

SPLIT_NAMES = [
    "train",
    "validation",
    "test"
]

DATASET_PREPARATION_REPORT_DIR = (
    REPORTS_DIR / "dataset_preparation"
)

SPLIT_MANIFEST_PATH = (
    DATASET_PREPARATION_REPORT_DIR
    / "split_manifest.json"
)

APPROVED_ENGINEERED_FEATURES = [

    # Financial features
    "log_amount",
    "log_sender_balance",
    "amount_balance_ratio",
    "full_balance_transfer",
    "amount_exceeds_balance",
    "zero_sender_balance",
    "zero_amount",
    "is_outgoing",
    "expected_sender_balance",

    # Account features
    "receiver_is_merchant",
    "zero_receiver_balance",
    "log_receiver_balance",

    # Time features
    "hour_sin",
    "hour_cos",
    "is_night",
    "is_morning",
    "is_afternoon",
    "is_evening",

    # Historical features
    "receiver_previous_txn_count",
    "is_new_receiver",
    "receiver_previous_total_amount",
    "receiver_previous_avg_amount",
    "receiver_amount_to_history_ratio",
    "receiver_amount_deviation",
    "receiver_txn_count_1h",
    "receiver_total_amount_1h",
    "receiver_avg_amount_1h",
    "receiver_txn_count_24h",
    "receiver_total_amount_24h",
    "receiver_avg_amount_24h",
    "receiver_hours_since_last_txn",
    "receiver_observed_age_hours",
    "receiver_activity_concentration_1h",
    "receiver_activity_concentration_24h"
]

APPROVED_MODEL_FEATURES = (
    RAW_BASELINE_FEATURES
    + APPROVED_ENGINEERED_FEATURES
)

PREPROCESSING_ARTIFACT_DIR = (
    MODELS_DIR / "preprocessing"
)

EXPERIMENT_MANIFEST_PATH = (
    DATASET_PREPARATION_REPORT_DIR
    / "experiment_manifest.json"
)

ARTIFACT_CHECKSUMS_PATH = (
    DATASET_PREPARATION_REPORT_DIR
    / "artifact_checksums.json"
)

ENVIRONMENT_MANIFEST_PATH = (
    DATASET_PREPARATION_REPORT_DIR
    / "environment_manifest.json"
)

PREPROCESSING_CONFIG_PATH = (
    DATASET_PREPARATION_REPORT_DIR
    / "preprocessing_configurations.json"
)

EXPERIMENT_VERSION = "1.0.0"

SUPPORTED_MODEL_TYPES = [
    "logistic",
    "random_forest",
    "xgboost"
]

# ==========================================
# PHASE 5: MODEL TRAINING CONFIGURATION
# ==========================================

BASELINE_MODELS_DIR = MODELS_DIR / "baseline"

MODEL_TRAINING_REPORT_DIR = (
    REPORTS_DIR / "model_training"
)

MODEL_TRAINING_FIGURES_DIR = (
    MODEL_TRAINING_REPORT_DIR / "figures"
)

MODEL_TRAINING_MANIFEST_PATH = (
    MODEL_TRAINING_REPORT_DIR
    / "model_training_manifest.json"
)

MODEL_COMPARISON_PATH = (
    MODEL_TRAINING_REPORT_DIR
    / "model_comparison.csv"
)

BASELINE_MODEL_TYPES = [
    "dummy",
    "logistic",
    "random_forest"
]

SUPPORTED_WEIGHTING_STRATEGIES = [
    "unweighted",
    "balanced"
]

DEFAULT_CLASSIFICATION_THRESHOLD = 0.5

MODEL_SELECTION_METRIC = "average_precision"

LOGISTIC_MAX_ITER = 500

LOGISTIC_SOLVER = "lbfgs"

RF_N_ESTIMATORS = 50

RF_MAX_DEPTH = 12

RF_MIN_SAMPLES_LEAF = 20

RF_N_JOBS = 2