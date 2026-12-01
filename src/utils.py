"""Utility functions for FraudGuard AI."""

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def dataframe_memory_mib(
    df: pd.DataFrame
) -> float:

    return (
        df.memory_usage(deep=True).sum()
        / 1024**2
    )


def optimize_history_dtypes(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Optimise historical feature data types
    while preserving financial precision.
    """

    before_memory = dataframe_memory_mib(df)

    optimized = df.copy()

    for column in optimized.columns:

        series = optimized[column]

        # Binary indicator

        if column in [
            "is_new_receiver",
            "is_new_sender"
        ]:

            if not series.isin([0, 1]).all():
                raise ValueError(
                    f"Invalid binary values: {column}"
                )

            optimized[column] = (
                series.astype("int8")
            )

        # Historical transaction counts

        elif (

            "_txn_count_" in column

            or column.endswith(
                "_previous_txn_count"
            )

        ):

            if not pd.api.types.is_integer_dtype(series):
                raise TypeError(
                    f"Expected integer counts: {column}"
                )

            if series.isna().any():
                raise ValueError(
                    f"Missing counts: {column}"
                )

            if not series.between(
                0, np.iinfo(np.int32).max
            ).all():

                raise ValueError(
                    f"Count outside int32 range: {column}"
                )

            optimized[column] = (
                series.astype("int32")
            )

        # Observed account age

        elif column.endswith(
            "_observed_age_hours"
        ):

            if not pd.api.types.is_integer_dtype(series):
                raise TypeError(
                    f"Expected integer age: {column}"
                )

            if series.isna().any():
                raise ValueError(
                    f"Missing age: {column}"
                )

            if not series.between(
                0, np.iinfo(np.int16).max
            ).all():

                raise ValueError(
                    f"Age outside int16 range: {column}"
                )

            optimized[column] = (
                series.astype("int16")
            )

        # Recency

        elif column.endswith(
            "_hours_since_last_txn"
        ):

            valid = series.dropna()

            if not np.isfinite(valid).all():
                raise ValueError(
                    f"Invalid recency: {column}"
                )

            if not valid.between(1, 2**24).all():
                raise ValueError(
                    f"Recency outside supported range: {column}"
                )

            if not (valid == np.floor(valid)).all():
                raise ValueError(
                    f"Non-integer recency: {column}"
                )

            optimized[column] = (
                series.astype("float32")
            )

        # Activity concentration

        elif "_activity_concentration_" in column:

            valid = series.dropna()

            if not valid.between(0, 1).all():
                raise ValueError(
                    f"Invalid concentration: {column}"
                )

            optimized[column] = (
                series.astype("float32")
            )

    after_memory = dataframe_memory_mib(
        optimized
    )

    logger.info(
        "Memory before optimisation: %.2f MiB",
        before_memory
    )

    logger.info(
        "Memory after optimisation: %.2f MiB",
        after_memory
    )

    return optimized

import os
import time
import threading
import psutil


def profile_execution(
    function,
    *args,
    sampling_interval=0.01,
    **kwargs
):
    """
    Execute a function and measure its runtime
    and sampled peak process memory.
    """

    if sampling_interval <= 0:
        raise ValueError(
            "Sampling interval must be positive."
        )

    process = psutil.Process(os.getpid())

    memory_before = process.memory_info().rss

    peak_memory = memory_before

    stop_event = threading.Event()

    def monitor_memory():

        nonlocal peak_memory

        while not stop_event.is_set():

            current_memory = (
                process.memory_info().rss
            )

            peak_memory = max(
                peak_memory,
                current_memory
            )

            stop_event.wait(sampling_interval)

    monitor = threading.Thread(
        target=monitor_memory,
        daemon=True
    )

    monitor.start()

    start_time = time.perf_counter()

    try:

        result = function(*args, **kwargs)

    finally:

        execution_time = (
            time.perf_counter() - start_time
        )

        stop_event.set()

        monitor.join()

    memory_after = process.memory_info().rss

    peak_memory = max(
        peak_memory,
        memory_after
    )

    report = {

        "execution_time_seconds": execution_time,

        "memory_before_mib":
            memory_before / 1024**2,

        "memory_after_mib":
            memory_after / 1024**2,

        "peak_memory_mib":
            peak_memory / 1024**2,

        "peak_memory_increase_mib":
            (peak_memory - memory_before)
            / 1024**2,

        "rss_change_mib":
            (memory_after - memory_before)
            / 1024**2

    }

    return result, report