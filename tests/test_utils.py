import numpy as np
import pandas as pd
import pytest

from src.utils import (
    dataframe_memory_mib,
    optimize_history_dtypes
)


@pytest.fixture
def sample_history():

    return pd.DataFrame({

        "receiver_previous_txn_count": [
            0, 10, 20
        ],

        "is_new_receiver": [
            1, 0, 0
        ],

        "receiver_observed_age_hours": [
            0, 24, 100
        ],

        "receiver_hours_since_last_txn": [
            np.nan, 2.0, 5.0
        ],

        "receiver_activity_concentration_1h": [
            np.nan, 0.2, 0.1
        ],

        "receiver_previous_total_amount": [
            0.0, 100000.50, 200000.75
        ]

    })


def test_dataframe_memory(sample_history):

    assert dataframe_memory_mib(
        sample_history
    ) > 0


def test_optimized_dtypes(sample_history):

    optimized = optimize_history_dtypes(
        sample_history
    )

    expected = {

        "receiver_previous_txn_count": "int32",

        "is_new_receiver": "int8",

        "receiver_observed_age_hours": "int16",

        "receiver_hours_since_last_txn": "float32",

        "receiver_activity_concentration_1h": "float32",

        "receiver_previous_total_amount": "float64"

    }

    for column, dtype in expected.items():

        assert str(
            optimized[column].dtype
        ) == dtype


def test_optimized_values(sample_history):

    optimized = optimize_history_dtypes(
        sample_history
    )

    np.testing.assert_allclose(

        sample_history.to_numpy(),

        optimized.to_numpy(),

        rtol=1e-6,

        atol=0,

        equal_nan=True

    )


def test_missing_values_preserved(sample_history):

    optimized = optimize_history_dtypes(
        sample_history
    )

    pd.testing.assert_frame_equal(

        sample_history.isna(),

        optimized.isna()

    )


def test_memory_reduction(sample_history):

    optimized = optimize_history_dtypes(
        sample_history
    )

    assert (

        dataframe_memory_mib(optimized)

        < dataframe_memory_mib(sample_history)

    )


def test_original_dataframe_unchanged(sample_history):

    original = sample_history.copy(deep=True)

    optimize_history_dtypes(sample_history)

    pd.testing.assert_frame_equal(

        original,

        sample_history

    )


def test_invalid_binary_value(sample_history):

    invalid = sample_history.copy()

    invalid.loc[0, "is_new_receiver"] = 2

    with pytest.raises(
        ValueError,
        match="Invalid binary values"
    ):

        optimize_history_dtypes(invalid)


def test_age_overflow(sample_history):

    invalid = sample_history.copy()

    invalid.loc[
        0, "receiver_observed_age_hours"
    ] = 40000

    with pytest.raises(
        ValueError,
        match="Age outside int16 range"
    ):

        optimize_history_dtypes(invalid)


def test_invalid_concentration(sample_history):

    invalid = sample_history.copy()

    invalid.loc[
        0, "receiver_activity_concentration_1h"
    ] = 1.5

    with pytest.raises(
        ValueError,
        match="Invalid concentration"
    ):

        optimize_history_dtypes(invalid)


def test_financial_precision(sample_history):

    optimized = optimize_history_dtypes(
        sample_history
    )

    pd.testing.assert_series_equal(

        sample_history[
            "receiver_previous_total_amount"
        ],

        optimized[
            "receiver_previous_total_amount"
        ]

    )

from src.utils import profile_execution


def test_profile_execution_result():

    result, report = profile_execution(
        sum,
        [10, 20, 30]
    )

    assert result == 60

    assert report[
        "execution_time_seconds"
    ] >= 0

    assert report[
        "peak_memory_increase_mib"
    ] >= 0


def test_profile_execution_peak_memory():

    result, report = profile_execution(
        lambda: np.zeros(1000)
    )

    assert len(result) == 1000

    assert (

        report["peak_memory_mib"]

        >= report["memory_before_mib"]

    )


def test_profile_execution_exception():

    def failing_function():

        raise ValueError("Test failure")

    with pytest.raises(
        ValueError,
        match="Test failure"
    ):

        profile_execution(failing_function)


def test_profile_invalid_sampling_interval():

    with pytest.raises(ValueError):

        profile_execution(
            sum,
            [1, 2, 3],
            sampling_interval=0
        )