"""
Memory-efficient dataset loading for FraudGuard AI.
"""

import logging
import time
import csv
from pathlib import Path

import pandas as pd
import numpy as np
from configs.settings import (
    RAW_DATA_PATH,
    DTYPE_MAPPING
)

from src.validation import (
    validate_schema,
    validate_data_types,
    validate_data_quality
)


logger = logging.getLogger(__name__)


from configs.settings import FEATURE_DATA_PATH


def load_dataset(
    file_path: str | Path = RAW_DATA_PATH,
    nrows: int | None = None,
    validate: bool = True
) -> pd.DataFrame:
    """
    Load the PaySim dataset using optimised data types.

    Validate CSV headers and integer ranges before
    converting to memory-efficient data types.
    """

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    logger.info("Loading dataset: %s", file_path)

    start_time = time.perf_counter()

    # 1. Detect duplicate CSV column names

    with open(
        file_path,
        "r",
        encoding="utf-8-sig",
        newline=""
    ) as file:

        raw_header = next(csv.reader(file), [])

    if len(raw_header) != len(set(raw_header)):
        raise ValueError(
            "Duplicate CSV column names detected."
        )

    # 2. Validate column names

    header = pd.read_csv(file_path, nrows=0)

    validate_schema(header)

    # 3. Create a safe dtype mapping

    safe_dtype_mapping = DTYPE_MAPPING.copy()

    safe_dtype_mapping.update({
        "step": "Int64",
        "isFraud": "Int64",
        "isFlaggedFraud": "Int64"
    })

    # 4. Load dataset using safe data types

    df = pd.read_csv(
        file_path,
        dtype=safe_dtype_mapping,
        nrows=nrows
    )

    # 5. Validate integer ranges before narrowing

    df = validate_and_cast_integer_columns(df)

    # 6. Validate loaded dataset

    if validate:
        validate_data_types(df)
        validate_data_quality(df)

    # 7. Calculate execution time and memory usage

    elapsed_time = time.perf_counter() - start_time

    memory_mib = (
        df.memory_usage(deep=True).sum()
        / 1024**2
    )

    # 8. Log dataset information

    logger.info(
        "Dataset loaded: %s rows, %s columns",
        f"{len(df):,}",
        df.shape[1]
    )

    logger.info(
        "Memory usage: %.2f MiB",
        memory_mib
    )

    logger.info(
        "Loading and validation time: %.2f seconds",
        elapsed_time
    )

    return df

def load_feature_dataset(
    file_path=FEATURE_DATA_PATH,
    columns=None,
    filters=None
) -> pd.DataFrame:
    """
    Load the processed FraudGuard AI dataset.

    Supports selective column loading
    and Parquet predicate filtering.
    """

    file_path = Path(file_path)

    if not file_path.is_file():

        raise FileNotFoundError(
            f"Feature dataset not found: {file_path}"
        )

    if columns is not None:

        columns = list(columns)

        if not columns:

            raise ValueError(
                "Column selection cannot be empty."
            )

        if len(columns) != len(set(columns)):

            raise ValueError(
                "Duplicate column selection."
            )

    return pd.read_parquet(
        file_path,
        engine="pyarrow",
        columns=columns,
        filters=filters
    )

def validate_and_cast_integer_columns(df):
    """
    Validate integer ranges before narrowing dtypes.
    """

    integer_rules = {

        "step": (
            1,
            np.iinfo(np.int16).max,
            "int16"
        ),

        "isFraud": (
            0,
            1,
            "int8"
        ),

        "isFlaggedFraud": (
            0,
            1,
            "int8"
        )
    }

    for column, (
        minimum,
        maximum,
        dtype
    ) in integer_rules.items():

        if column not in df.columns:
            raise ValueError(
                f"Missing integer column: {column}"
            )

        values = df[column]

        if values.isna().any():
            raise ValueError(
                f"Missing values in {column}"
            )

        if not pd.api.types.is_integer_dtype(
            values
        ):
            raise ValueError(
                f"{column} must contain integers."
            )

        if not values.between(
            minimum,
            maximum
        ).all():

            raise ValueError(
                f"Invalid integer range in {column}"
            )

        df[column] = values.astype(dtype)

    return df