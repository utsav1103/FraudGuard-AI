"""
Memory-efficient dataset loading for FraudGuard AI.
"""

import logging
import time

from pathlib import Path

import pandas as pd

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


def load_dataset(
    file_path: str | Path = RAW_DATA_PATH,
    nrows: int | None = None,
    validate: bool = True
) -> pd.DataFrame:
    """
    Load the PaySim dataset using optimised data types.

    Parameters
    ----------
    file_path:
        Path to the dataset CSV file.

    nrows:
        Number of rows to load.
        None loads the complete dataset.

    validate:
        Whether to perform data type and quality checks.

    Returns
    -------
    pd.DataFrame:
        Loaded transaction dataset.
    """

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    logger.info("Loading dataset: %s", file_path)

    start_time = time.perf_counter()

    # Validate column names before loading all records

    header = pd.read_csv(file_path, nrows=0)

    validate_schema(header)

    # Load dataset using optimised data types

    df = pd.read_csv(
        file_path,
        dtype=DTYPE_MAPPING,
        nrows=nrows
    )

    # Validate loaded dataset

    if validate:
        validate_data_types(df)
        validate_data_quality(df)

    elapsed_time = time.perf_counter() - start_time

    memory_mib = (
        df.memory_usage(deep=True).sum()
        / 1024**2
    )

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

from configs.settings import FEATURE_DATA_PATH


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

