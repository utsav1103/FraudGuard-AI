import pandas as pd
import pytest

from src.model_dataset import (
    get_partition_filters,
    load_model_partition,
    separate_predictors_target,
    prepare_model_partition
)

from src.preprocessing import validate_predictor_columns


@pytest.fixture
def sample_model_data():

    return pd.DataFrame({

        "step": [
            1, 445,
            446, 594,
            595, 743
        ],

        "type": [
            "TRANSFER",
            "PAYMENT",
            "CASH_OUT",
            "PAYMENT",
            "TRANSFER",
            "CASH_OUT"
        ],

        "amount": [
            100., 200., 300.,
            400., 500., 600.
        ],

        "oldbalanceOrg": [
            1000., 2000., 3000.,
            4000., 5000., 6000.
        ],

        "isFraud": [0, 1, 0, 1, 0, 1]
    })


@pytest.fixture
def sample_parquet(tmp_path, sample_model_data):

    path = tmp_path / "features.parquet"

    sample_model_data.to_parquet(
        path,
        index=False
    )

    return path


@pytest.fixture
def features():

    return [
        "type",
        "amount",
        "oldbalanceOrg"
    ]

@pytest.mark.parametrize(
    "split_name, expected_steps",
    [
        ("train", [1, 445]),
        ("validation", [446, 594]),
        ("test", [595, 743])
    ]
)
def test_partition_loading(
    sample_parquet,
    features,
    split_name,
    expected_steps
):

    result = load_model_partition(
        features,
        split_name,
        sample_parquet
    )

    assert result["step"].tolist() == expected_steps


def test_unknown_partition():

    with pytest.raises(ValueError):

        get_partition_filters("unknown")


def test_selected_columns(
    sample_parquet,
    features
):

    result = load_model_partition(
        features,
        "train",
        sample_parquet
    )

    assert result.columns.tolist() == (
        ["step"] + features + ["isFraud"]
    )


def test_missing_file(tmp_path, features):

    with pytest.raises(FileNotFoundError):

        load_model_partition(
            features,
            "train",
            tmp_path / "missing.parquet"
        )

def test_prepare_partition(
    sample_parquet,
    features
):

    X, y = prepare_model_partition(
        features,
        "train",
        sample_parquet
    )

    assert X.shape == (2, 3)

    assert y.shape == (2,)


def test_predictor_order(
    sample_model_data,
    features
):

    X, y = separate_predictors_target(
        sample_model_data,
        features
    )

    assert X.columns.tolist() == features


def test_target_alignment(
    sample_model_data,
    features
):

    X, y = separate_predictors_target(
        sample_model_data,
        features
    )

    assert X.index.equals(y.index)


def test_missing_predictor(sample_model_data):

    with pytest.raises(ValueError):

        separate_predictors_target(
            sample_model_data,
            ["log_amount"]
        )


def test_target_preserved(
    sample_model_data,
    features
):

    X, y = separate_predictors_target(
        sample_model_data,
        features
    )

    pd.testing.assert_series_equal(
        y,
        sample_model_data["isFraud"]
    )

@pytest.mark.parametrize(
    "invalid_features",
    [
        [],
        ["amount", "amount"],
        ["isFraud"],
        ["isFlaggedFraud"],
        ["newbalanceOrig"],
        ["step"],
        ["transaction_hour"],
        ["unknown_feature"]
    ]
)
def test_invalid_predictors(invalid_features):

    with pytest.raises(ValueError):

        validate_predictor_columns(
            invalid_features
        )


def test_valid_predictors(features):

    result = validate_predictor_columns(
        features
    )

    assert result == features