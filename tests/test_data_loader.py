import pytest

from src.data_loader import load_dataset
from configs.settings import EXPECTED_COLUMNS


def test_load_sample_dataset():

    df = load_dataset(nrows=100)

    assert df.shape == (100, 11)

    assert list(df.columns) == EXPECTED_COLUMNS


def test_missing_dataset():

    with pytest.raises(FileNotFoundError):

        load_dataset("nonexistent.csv")

import pandas as pd
import pytest

from src.data_loader import load_feature_dataset


@pytest.fixture
def parquet_test_file(tmp_path):

    sample = pd.DataFrame({

        "step": [1, 2, 3, 4],

        "amount": [
            100., 200., 300., 400.
        ],

        "isFraud": [0, 0, 1, 0]
    })

    path = tmp_path / "features.parquet"

    sample.to_parquet(
        path,
        engine="pyarrow",
        compression="zstd",
        index=False
    )

    return path, sample


def test_load_feature_dataset(parquet_test_file):

    path, expected = parquet_test_file

    actual = load_feature_dataset(path)

    pd.testing.assert_frame_equal(
        actual,
        expected
    )


def test_feature_loader_selected_columns(
    parquet_test_file
):

    path, expected = parquet_test_file

    actual = load_feature_dataset(
        path,
        columns=["amount", "isFraud"]
    )

    pd.testing.assert_frame_equal(
        actual,
        expected[["amount", "isFraud"]]
    )


def test_feature_loader_filters(parquet_test_file):

    path, expected = parquet_test_file

    actual = load_feature_dataset(
        path,
        filters=[("step", "<=", 2)]
    )

    pd.testing.assert_frame_equal(
        actual.reset_index(drop=True),
        expected.iloc[:2].reset_index(drop=True)
    )


def test_feature_loader_missing_file(tmp_path):

    with pytest.raises(FileNotFoundError):

        load_feature_dataset(
            tmp_path / "missing.parquet"
        )


def test_feature_loader_duplicate_columns(
    parquet_test_file
):

    path, _ = parquet_test_file

    with pytest.raises(ValueError):

        load_feature_dataset(
            path,
            columns=["amount", "amount"]
        )


def test_feature_loader_empty_columns(
    parquet_test_file
):

    path, _ = parquet_test_file

    with pytest.raises(ValueError):

        load_feature_dataset(
            path,
            columns=[]
        )