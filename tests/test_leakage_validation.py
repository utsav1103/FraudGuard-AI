import numpy as np
import pandas as pd
import pytest

from src.leakage_validation import (
    validate_partition_contents,
    validate_temporal_integrity
)

from src.data_loader import (
    validate_and_cast_integer_columns
)

from src.data_splitter import chronological_split


@pytest.fixture
def sample_data():

    return pd.DataFrame({

        "step": [
            1, 445,
            446, 594,
            595, 743
        ],

        "amount": [
            100., 200., 300.,
            400., 500., 600.
        ],

        "isFraud": [
            0, 1, 0, 1, 0, 1
        ]
    })


@pytest.fixture
def sample_parquet(tmp_path, sample_data):

    path = tmp_path / "features.parquet"

    sample_data.to_parquet(

        path,

        index=False,

        row_group_size=3
    )

    return path


@pytest.fixture
def integer_data():

    return pd.DataFrame({

        "step": [1, 2, 3],

        "isFraud": [0, 1, 0],

        "isFlaggedFraud": [0, 0, 0]
    })

@pytest.mark.parametrize(
    "split_name",
    ["train", "validation", "test"]
)
def test_exact_partition_integrity(
    sample_parquet,
    split_name
):

    result = validate_partition_contents(

        ["amount"],

        split_name,

        sample_parquet
    )

    assert result["status"] == "PASSED"

    assert result["verified_rows"] == 2

def test_temporal_integrity(sample_data):

    partitions = chronological_split(
        sample_data, 445, 594
    )

    result = validate_temporal_integrity(
        partitions
    )

    assert result["total_rows"] == 6


def test_invalid_partition_names(sample_data):

    partitions = chronological_split(
        sample_data, 445, 594
    )

    del partitions["test"]

    with pytest.raises(ValueError):

        validate_temporal_integrity(
            partitions
        )


def test_invalid_training_boundary(sample_data):

    partitions = chronological_split(
        sample_data, 445, 594
    )

    partitions["train"].loc[0, "step"] = 500

    with pytest.raises(ValueError):

        validate_temporal_integrity(
            partitions
        )


def test_invalid_testing_boundary(sample_data):

    partitions = chronological_split(
        sample_data, 445, 594
    )

    partitions["test"].loc[4, "step"] = 500

    with pytest.raises(ValueError):

        validate_temporal_integrity(
            partitions
        )

def test_prohibited_predictor(sample_parquet):

    with pytest.raises(ValueError):

        validate_partition_contents(

            ["isFraud"],

            "train",

            sample_parquet
        )


def test_unknown_partition(sample_parquet):

    with pytest.raises(ValueError):

        validate_partition_contents(

            ["amount"],

            "unknown",

            sample_parquet
        )

@pytest.mark.parametrize(
    "column, invalid_value",
    [
        ("step", 0),
        ("step", -1),
        ("step", 32768),
        ("step", 65536),
        ("isFraud", 2),
        ("isFraud", 256),
        ("isFlaggedFraud", -1),
        ("isFlaggedFraud", 256)
    ]
)
def test_invalid_integer_ranges(
    integer_data,
    column,
    invalid_value
):

    invalid = integer_data.copy()

    invalid.loc[0, column] = invalid_value

    with pytest.raises(ValueError):

        validate_and_cast_integer_columns(
            invalid
        )
def test_valid_integer_cast(integer_data):

    result = validate_and_cast_integer_columns(
        integer_data
    )

    assert result["step"].dtype == np.int16

    assert result["isFraud"].dtype == np.int8

    assert result["isFlaggedFraud"].dtype == np.int8


def test_missing_integer_value(integer_data):

    invalid = integer_data.copy()

    invalid["step"] = invalid["step"].astype(
        "Int64"
    )

    invalid.loc[0, "step"] = pd.NA

    with pytest.raises(ValueError):

        validate_and_cast_integer_columns(
            invalid
        )


def test_fractional_integer_value(integer_data):

    invalid = integer_data.copy()

    invalid["step"] = invalid["step"].astype(
        float
    )

    invalid.loc[0, "step"] = 1.5

    with pytest.raises(ValueError):

        validate_and_cast_integer_columns(
            invalid
        )