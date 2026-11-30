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