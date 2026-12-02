import logging

import pandas as pd

from configs.settings import (
    FEATURE_DATA_PATH,
    TIME_COLUMN,
    TARGET_COLUMN,
    TRAIN_END_STEP,
    VALIDATION_END_STEP
)

from src.data_loader import load_feature_dataset

from src.preprocessing import validate_predictor_columns

from src.data_splitter import validate_split_input

logger = logging.getLogger(__name__)

def get_partition_filters(split_name: str) -> list:
    """
    Generate Parquet filters for a chronological partition.
    """

    filters = {

        "train": [
            (TIME_COLUMN, "<=", TRAIN_END_STEP)
        ],

        "validation": [
            (TIME_COLUMN, ">", TRAIN_END_STEP),
            (TIME_COLUMN, "<=", VALIDATION_END_STEP)
        ],

        "test": [
            (TIME_COLUMN, ">", VALIDATION_END_STEP)
        ]
    }

    if split_name not in filters:
        raise ValueError(
            f"Unknown partition: {split_name}"
        )

    return filters[split_name]

def load_model_partition(
    feature_columns,
    split_name: str,
    file_path=FEATURE_DATA_PATH
) -> pd.DataFrame:
    """
    Load selected predictors and metadata
    for one chronological partition.
    """

    feature_columns = validate_predictor_columns(
        feature_columns
    )

    filters = get_partition_filters(split_name)

    required_columns = (
        [TIME_COLUMN]
        + feature_columns
        + [TARGET_COLUMN]
    )

    partition = load_feature_dataset(
        file_path=file_path,
        columns=required_columns,
        filters=filters
    )

    validate_split_input(partition)

    if set(partition[TARGET_COLUMN].unique()) != {0, 1}:
        raise ValueError(
            f"{split_name} must contain both classes."
        )

    for column, operator, boundary in filters:

        if operator == "<=":
            valid = partition[column] <= boundary

        elif operator == ">":
            valid = partition[column] > boundary

        else:
            raise ValueError(
                f"Unsupported operator: {operator}"
            )

        if not valid.all():
            raise ValueError(
                f"Invalid time range in {split_name}."
            )

    logger.info(
        "%s | Rows: %s | Predictors: %s",
        split_name,
        len(partition),
        len(feature_columns)
    )

    return partition

def separate_predictors_target(
    df: pd.DataFrame,
    feature_columns
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Separate approved predictors from target labels.
    """

    feature_columns = validate_predictor_columns(
        feature_columns
    )

    validate_split_input(df)

    required_columns = (
        feature_columns + [TARGET_COLUMN]
    )

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing columns: {missing_columns}"
        )

    X = df.loc[:, feature_columns].copy()

    y = df[TARGET_COLUMN].copy()

    if not X.index.equals(y.index):
        raise ValueError(
            "Predictor and target index mismatch."
        )

    return X, y

def prepare_model_partition(
    feature_columns,
    split_name: str,
    file_path=FEATURE_DATA_PATH
) -> tuple[pd.DataFrame, pd.Series]:
    """
    Load and prepare X and y for one model partition.
    """

    partition = load_model_partition(
        feature_columns=feature_columns,
        split_name=split_name,
        file_path=file_path
    )

    X, y = separate_predictors_target(
        partition,
        feature_columns
    )

    return X, y