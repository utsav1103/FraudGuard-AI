import logging

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from configs.settings import (
    FEATURE_DATA_PATH,
    TIME_COLUMN,
    TARGET_COLUMN,
    TRAIN_END_STEP,
    VALIDATION_END_STEP
)

from src.preprocessing import (
    validate_predictor_columns
)

from src.model_dataset import (
    load_model_partition
)

logger = logging.getLogger(__name__)

def validate_partition_contents(
    feature_columns,
    split_name,
    file_path=FEATURE_DATA_PATH
):
    """
    Compare a filtered partition against the original
    Parquet row groups without loading the full dataset.
    """

    features = validate_predictor_columns(
        feature_columns
    )

    partition = load_model_partition(
        features,
        split_name,
        file_path
    )

    columns = (
        [TIME_COLUMN]
        + features
        + [TARGET_COLUMN]
    )

    parquet_file = pq.ParquetFile(file_path)

    offset = 0

    for group_index in range(
        parquet_file.num_row_groups
    ):

        group = parquet_file.read_row_group(
            group_index,
            columns=columns
        ).to_pandas()

        steps = group[TIME_COLUMN]

        if split_name == "train":

            mask = steps <= TRAIN_END_STEP

        elif split_name == "validation":

            mask = (
                (steps > TRAIN_END_STEP)
                & (steps <= VALIDATION_END_STEP)
            )

        elif split_name == "test":

            mask = steps > VALIDATION_END_STEP

        else:

            raise ValueError(
                f"Unknown partition: {split_name}"
            )

        expected = (
            group.loc[mask, columns]
            .reset_index(drop=True)
        )

        count = len(expected)

        if count == 0:
            continue

        actual = (
            partition.iloc[offset:offset + count]
            .reset_index(drop=True)
        )

        pd.testing.assert_frame_equal(
            actual,
            expected,
            check_dtype=True,
            check_exact=True
        )

        offset += count

    if offset != len(partition):
        raise ValueError(
            "Partition row coverage mismatch."
        )

    logger.info(
        "%s | Exact integrity verified | Rows: %s",
        split_name,
        offset
    )

    return {
        "split": split_name,
        "verified_rows": offset,
        "verified_predictors": len(features),
        "status": "PASSED"
    }

def validate_temporal_integrity(
    metadata_splits
):
    """
    Verify chronological separation and row coverage.
    """

    expected_names = {
        "train",
        "validation",
        "test"
    }

    if set(metadata_splits) != expected_names:
        raise ValueError(
            "Invalid partition names."
        )

    train = metadata_splits["train"]

    validation = metadata_splits["validation"]

    test = metadata_splits["test"]

    for name, partition in metadata_splits.items():

        if partition.empty:
            raise ValueError(
                f"Empty partition: {name}"
            )

        if not partition.index.is_unique:
            raise ValueError(
                f"Duplicate indices in {name}"
            )

        if not partition[TIME_COLUMN].is_monotonic_increasing:
            raise ValueError(
                f"Unsorted partition: {name}"
            )

    if train[TIME_COLUMN].max() > TRAIN_END_STEP:
        raise ValueError(
            "Invalid training boundary."
        )

    if not (
        (validation[TIME_COLUMN] > TRAIN_END_STEP)
        & (
            validation[TIME_COLUMN]
            <= VALIDATION_END_STEP
        )
    ).all():

        raise ValueError(
            "Invalid validation boundary."
        )

    if test[TIME_COLUMN].min() <= VALIDATION_END_STEP:
        raise ValueError(
            "Invalid testing boundary."
        )

    combined_index = (

        train.index

        .append(validation.index)

        .append(test.index)
    )

    if not combined_index.is_unique:
        raise ValueError(
            "Overlapping transaction indices."
        )

    return {
        "train_rows": len(train),
        "validation_rows": len(validation),
        "test_rows": len(test),
        "total_rows": len(combined_index),
        "status": "PASSED"
    }