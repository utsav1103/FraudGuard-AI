"""
Dataset and feature validation for FraudGuard AI.
"""

import pandas as pd

from configs.settings import (
    EXPECTED_COLUMNS,
    DTYPE_MAPPING,
    TRANSACTION_TYPES,
    TARGET_COLUMN
)


def validate_schema(df: pd.DataFrame) -> None:
    """
    Validate that the dataset contains all expected
    columns and no unexpected columns.
    """

    actual_columns = set(df.columns)
    expected_columns = set(EXPECTED_COLUMNS)

    missing_columns = expected_columns - actual_columns
    unexpected_columns = actual_columns - expected_columns

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    if unexpected_columns:
        raise ValueError(
            f"Unexpected columns: {sorted(unexpected_columns)}"
        )


def validate_data_types(df: pd.DataFrame) -> None:
    """
    Validate the data types of dataset columns.
    """

    for column, expected_dtype in DTYPE_MAPPING.items():

        actual_dtype = str(df[column].dtype)

        if actual_dtype != expected_dtype:
            raise TypeError(
                f"Column '{column}' has dtype "
                f"'{actual_dtype}', expected '{expected_dtype}'"
            )


def validate_data_quality(df: pd.DataFrame) -> None:
    """
    Validate basic dataset quality and constraints.
    """

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df.isna().any().any():
        raise ValueError("Dataset contains missing values.")

    if not df[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError("Invalid fraud target values.")

    if not df["isFlaggedFraud"].isin([0, 1]).all():
        raise ValueError("Invalid flagged fraud values.")

    if not df["type"].isin(TRANSACTION_TYPES).all():
        raise ValueError("Unknown transaction category.")

    if (df["step"] < 1).any():
        raise ValueError("Invalid transaction step.")

    financial_columns = [
        "amount",
        "oldbalanceOrg",
        "newbalanceOrig",
        "oldbalanceDest",
        "newbalanceDest"
    ]

    import numpy as np

    financial_values = df[financial_columns].to_numpy()

    if not np.isfinite(financial_values).all():
        raise ValueError("Non-finite financial values found.")

    if (financial_values < 0).any():
        raise ValueError("Negative financial values found.")

import numpy as np
import pandas as pd

from configs.settings import (
    MASTER_RAW_COLUMNS,
    EXPECTED_MASTER_COLUMN_COUNT,
    PROHIBITED_MASTER_COLUMNS,
    NON_PREDICTOR_COLUMNS,
    EXCLUDED_MODEL_COLUMNS,
    BINARY_FEATURES,
    CYCLICAL_FEATURES,
    BOUNDED_RATIO_FEATURES,
    MISSING_INDICATOR_FEATURES,
    TRANSACTION_TYPES
)


def validate_master_schema(
    df: pd.DataFrame
) -> None:

    if df.empty:
        raise ValueError(
            "Master dataset is empty."
        )

    if not df.columns.is_unique:
        raise ValueError(
            "Duplicate column names detected."
        )

    if not df.index.is_unique:
        raise ValueError(
            "Duplicate transaction indices detected."
        )

    missing_columns = (
        set(MASTER_RAW_COLUMNS)
        - set(df.columns)
    )

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    prohibited = (
        set(PROHIBITED_MASTER_COLUMNS)
        & set(df.columns)
    )

    if prohibited:
        raise ValueError(
            f"Prohibited columns detected: {prohibited}"
        )

    if df.shape[1] != EXPECTED_MASTER_COLUMN_COUNT:
        raise ValueError(
            f"Expected 45 columns, got {df.shape[1]}."
        )

def validate_transaction_integrity(
    master_df: pd.DataFrame,
    raw_df: pd.DataFrame
) -> None:

    if len(master_df) != len(raw_df):
        raise ValueError(
            "Transaction count mismatch."
        )

    if not master_df.index.equals(raw_df.index):
        raise ValueError(
            "Transaction index mismatch."
        )

    for column in MASTER_RAW_COLUMNS:

        if not master_df[column].equals(
            raw_df[column]
        ):
            raise ValueError(
                f"Original column modified: {column}"
            )

    if not master_df["step"].is_monotonic_increasing:
        raise ValueError(
            "Transactions are not chronological."
        )

    if not master_df["isFraud"].isin([0, 1]).all():
        raise ValueError(
            "Invalid fraud labels."
        )

def validate_numerical_features(
    df: pd.DataFrame
) -> None:

    numerical_columns = (
        df.select_dtypes(include="number")
        .columns
    )

    for column in numerical_columns:

        values = df[column].to_numpy()

        if np.isinf(values).any():
            raise ValueError(
                f"Infinite values in {column}."
            )

    allowed_missing = set(
        MISSING_INDICATOR_FEATURES
    )

    for column in df.columns:

        if column not in allowed_missing:

            if df[column].isna().any():

                raise ValueError(
                    f"Unexpected missing values in {column}."
                )
            
def validate_feature_ranges(
    df: pd.DataFrame
) -> None:

    for column in BINARY_FEATURES + [
        "sender_is_customer",
        "same_account",
        "receiver_is_customer",
        "receiver_balance_unavailable"
    ]:

        if column in df.columns:

            if not df[column].isin([0, 1]).all():

                raise ValueError(
                    f"Invalid binary values in {column}."
                )

    for column in CYCLICAL_FEATURES:

        if column in df.columns:

            if not df[column].between(
                -1.000001,
                1.000001
            ).all():

                raise ValueError(
                    f"Invalid cyclical range in {column}."
                )

    for column in BOUNDED_RATIO_FEATURES:

        if column in df.columns:

            observed = df[column].dropna()

            if not observed.between(0, 1).all():

                raise ValueError(
                    f"Invalid bounded ratio in {column}."
                )

    if not df["type"].isin(
        TRANSACTION_TYPES
    ).all():

        raise ValueError(
            "Unknown transaction category."
        )

    if not df["transaction_hour"].between(
        0, 23
    ).all():

        raise ValueError(
            "Invalid transaction hour."
        )

    if not df["transaction_day"].ge(1).all():

        raise ValueError(
            "Invalid transaction day."
        )

def validate_missingness_semantics(
    df: pd.DataFrame
) -> None:

    no_history = (
        df["receiver_previous_txn_count"] == 0
    )

    missing_rules = {

        "amount_balance_ratio":
            df["oldbalanceOrg"] == 0,

        "expected_sender_balance":
            df["is_outgoing"] == 0,

        "log_receiver_balance":
            df["receiver_is_merchant"] == 1,

        "receiver_previous_avg_amount":
            no_history,

        "receiver_amount_deviation":
            no_history,

        "receiver_hours_since_last_txn":
            no_history,

        "receiver_amount_to_history_ratio":
            no_history
            | (
                df["receiver_previous_avg_amount"] == 0
            ),

        "receiver_avg_amount_1h":
            df["receiver_txn_count_1h"] == 0,

        "receiver_avg_amount_24h":
            df["receiver_txn_count_24h"] == 0,

        "receiver_activity_concentration_1h":
            no_history,

        "receiver_activity_concentration_24h":
            no_history
    }

    for column, expected_missing in (
        missing_rules.items()
    ):

        actual_missing = df[column].isna()

        if not np.array_equal(
            actual_missing.to_numpy(),
            expected_missing.to_numpy()
        ):

            raise ValueError(
                f"Incorrect missingness in {column}."
            )
def validate_model_feature_sets(
    df: pd.DataFrame,
    feature_sets: dict
) -> None:

    prohibited = (
        set(EXCLUDED_MODEL_COLUMNS)
        | set(NON_PREDICTOR_COLUMNS)
    )

    for model_name, columns in (
        feature_sets.items()
    ):

        if not columns:

            raise ValueError(
                f"No predictors in {model_name}."
            )

        if len(columns) != len(set(columns)):

            raise ValueError(
                f"Duplicate predictors in {model_name}."
            )

        unavailable = (
            set(columns) - set(df.columns)
        )

        if unavailable:

            raise ValueError(
                f"Unavailable predictors: {unavailable}"
            )

        invalid = set(columns) & prohibited

        if invalid:

            raise ValueError(
                f"Leakage risk in {model_name}: {invalid}"
            )

def validate_master_dataset(
    master_df: pd.DataFrame,
    raw_df: pd.DataFrame,
    feature_sets: dict
) -> dict:

    validation_steps = [

        (
            "Master schema",
            lambda: validate_master_schema(
                master_df
            )
        ),

        (
            "Transaction integrity",
            lambda: validate_transaction_integrity(
                master_df,
                raw_df
            )
        ),

        (
            "Numerical features",
            lambda: validate_numerical_features(
                master_df
            )
        ),

        (
            "Feature ranges",
            lambda: validate_feature_ranges(
                master_df
            )
        ),

        (
            "Missingness semantics",
            lambda: validate_missingness_semantics(
                master_df
            )
        ),

        (
            "Model feature sets",
            lambda: validate_model_feature_sets(
                master_df,
                feature_sets
            )
        )
    ]

    results = {}

    for name, validator in validation_steps:

        validator()

        results[name] = "PASSED"

    return results