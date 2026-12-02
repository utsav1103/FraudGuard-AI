import logging

from numbers import Integral

import numpy as np
import pandas as pd

from configs.settings import (
    TIME_COLUMN,
    TARGET_COLUMN,
    TRAIN_END_STEP,
    VALIDATION_END_STEP
)

logger = logging.getLogger(__name__)

def validate_split_input(
    df: pd.DataFrame
) -> None:
    """
    Validate input before chronological splitting.
    """

    if df.empty:
        raise ValueError("Dataset cannot be empty.")

    if not df.columns.is_unique:
        raise ValueError("Duplicate columns detected.")

    required_columns = [
        TIME_COLUMN,
        TARGET_COLUMN
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if not df.index.is_unique:
        raise ValueError(
            "Dataset index must be unique."
        )

    if df[TIME_COLUMN].isna().any():
        raise ValueError(
            "Missing time values detected."
        )

    if df[TARGET_COLUMN].isna().any():
        raise ValueError(
            "Missing target values detected."
        )

    if not pd.api.types.is_integer_dtype(
        df[TIME_COLUMN]
    ):
        raise ValueError(
            "Simulation steps must be integers."
        )

    if (df[TIME_COLUMN] < 1).any():
        raise ValueError(
            "Simulation steps must be positive."
        )

    if not df[TIME_COLUMN].is_monotonic_increasing:
        raise ValueError(
            "Dataset must be chronologically sorted."
        )

    if not df[TARGET_COLUMN].isin([0, 1]).all():
        raise ValueError(
            "Target must contain only 0 and 1."
        )

def validate_split_boundaries(
    df: pd.DataFrame,
    train_end: int,
    validation_end: int
) -> None:
    """
    Validate chronological splitting boundaries.
    """

    if (
        isinstance(train_end, bool)
        or isinstance(validation_end, bool)
        or not isinstance(train_end, Integral)
        or not isinstance(validation_end, Integral)
    ):
        raise ValueError(
            "Split boundaries must be integers."
        )

    min_step = int(df[TIME_COLUMN].min())
    max_step = int(df[TIME_COLUMN].max())

    if not (
        min_step <= train_end
        < validation_end
        < max_step
    ):
        raise ValueError(
            f"Invalid split boundaries: "
            f"train_end={train_end}, "
            f"validation_end={validation_end}, "
            f"dataset_range={min_step}-{max_step}"
        )

def create_split_masks(
    df: pd.DataFrame,
    train_end: int = TRAIN_END_STEP,
    validation_end: int = VALIDATION_END_STEP
) -> dict[str, pd.Series]:
    """
    Create non-overlapping chronological masks.
    """

    validate_split_input(df)

    validate_split_boundaries(
        df,
        train_end,
        validation_end
    )

    steps = df[TIME_COLUMN]

    masks = {
        "train": steps <= train_end,

        "validation": (
            (steps > train_end)
            & (steps <= validation_end)
        ),

        "test": steps > validation_end
    }

    for name, mask in masks.items():

        if not mask.any():
            raise ValueError(
                f"{name} partition is empty."
            )

    return masks

def validate_split_integrity(
    original_df: pd.DataFrame,
    partitions: dict[str, pd.DataFrame],
    require_both_classes: bool = True
) -> None:
    """
    Verify chronological separation,
    transaction coverage and label integrity.
    """

    expected_names = {
        "train",
        "validation",
        "test"
    }

    if set(partitions) != expected_names:
        raise ValueError(
            "Expected train, validation and test partitions."
        )

    train = partitions["train"]
    validation = partitions["validation"]
    test = partitions["test"]

    for name, partition in partitions.items():

        if partition.empty:
            raise ValueError(
                f"{name} partition is empty."
            )

        if not partition.index.is_unique:
            raise ValueError(
                f"Duplicate index in {name}."
            )

        if not partition[TIME_COLUMN].is_monotonic_increasing:
            raise ValueError(
                f"{name} is not chronologically sorted."
            )

        if require_both_classes:

            if set(partition[TARGET_COLUMN].unique()) != {0, 1}:
                raise ValueError(
                    f"{name} must contain both target classes."
                )

    if not (
        train[TIME_COLUMN].max()
        < validation[TIME_COLUMN].min()
    ):
        raise ValueError(
            "Training and validation time overlap."
        )

    if not (
        validation[TIME_COLUMN].max()
        < test[TIME_COLUMN].min()
    ):
        raise ValueError(
            "Validation and testing time overlap."
        )

    combined_index = (
        train.index
        .append(validation.index)
        .append(test.index)
    )

    if not combined_index.is_unique:
        raise ValueError(
            "Overlapping transaction indices detected."
        )

    if not combined_index.equals(original_df.index):
        raise ValueError(
            "Transaction coverage or ordering mismatch."
        )

    for name, partition in partitions.items():

        expected = original_df.loc[
            partition.index,
            [TIME_COLUMN, TARGET_COLUMN]
        ]

        actual = partition[
            [TIME_COLUMN, TARGET_COLUMN]
        ]

        if not actual.equals(expected):
            raise ValueError(
                f"Time or target values modified in {name}."
            )

    logger.info(
        "Split integrity validation passed."
    )

def chronological_split(
    df: pd.DataFrame,
    train_end: int = TRAIN_END_STEP,
    validation_end: int = VALIDATION_END_STEP,
    require_both_classes: bool = True
) -> dict[str, pd.DataFrame]:
    """
    Create chronological train, validation
    and test datasets.
    """

    masks = create_split_masks(
        df,
        train_end=train_end,
        validation_end=validation_end
    )

    partitions = {
        name: df.loc[mask].copy()
        for name, mask in masks.items()
    }

    validate_split_integrity(
        original_df=df,
        partitions=partitions,
        require_both_classes=require_both_classes
    )

    for name, partition in partitions.items():

        logger.info(
            "%s | Rows: %s | Steps: %s-%s",
            name,
            len(partition),
            partition[TIME_COLUMN].min(),
            partition[TIME_COLUMN].max()
        )

    return partitions
