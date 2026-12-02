import joblib
import numpy as np
import pandas as pd
import pytest

from src.preprocessing import convert_to_float32

from src.training_preprocessing import (
    validate_transformed_matrix,
    validate_preprocessing_input,
    fit_training_preprocessor,
    transform_model_partition
)


@pytest.fixture
def sample_predictors():

    return pd.DataFrame({

        "type": [
            "TRANSFER",
            "PAYMENT",
            "CASH_OUT",
            "TRANSFER"
        ],

        "amount": [
            100., 200., 300., 400.
        ],

        "oldbalanceOrg": [
            1000., 2000., 3000., 4000.
        ]
    })


@pytest.fixture
def features():

    return [
        "type",
        "amount",
        "oldbalanceOrg"
    ]

@pytest.mark.parametrize(
    "model_type",
    [
        "logistic",
        "random_forest",
        "xgboost"
    ]
)
def test_training_preprocessing(
    sample_predictors,
    features,
    model_type
):

    pipeline, matrix, names = (
        fit_training_preprocessor(
            sample_predictors,
            features,
            model_type
        )
    )

    assert matrix.shape == (4, 7)

    assert matrix.dtype == np.float32

    assert len(names) == 7

@pytest.mark.parametrize(
    "model_type",
    [
        "logistic",
        "random_forest",
        "xgboost"
    ]
)
def test_future_transformation(
    sample_predictors,
    features,
    model_type
):

    pipeline, _, _ = fit_training_preprocessor(
        sample_predictors,
        features,
        model_type
    )

    future = sample_predictors.copy()

    future["amount"] *= 100

    before = joblib.hash(pipeline)

    transformed = transform_model_partition(
        pipeline,
        future,
        model_type
    )

    after = joblib.hash(pipeline)

    assert transformed.shape == (4, 7)

    assert before == after

def test_target_leakage(
    sample_predictors,
    features
):

    invalid = sample_predictors.copy()

    invalid["isFraud"] = [0, 1, 0, 1]

    with pytest.raises(ValueError):

        validate_preprocessing_input(
            invalid,
            features
        )


def test_incorrect_feature_order(
    sample_predictors,
    features
):

    invalid = sample_predictors[
        features[::-1]
    ]

    with pytest.raises(ValueError):

        validate_preprocessing_input(
            invalid,
            features
        )


def test_empty_predictors(
    sample_predictors,
    features
):

    with pytest.raises(ValueError):

        validate_preprocessing_input(
            sample_predictors.iloc[:0],
            features
        )


def test_duplicate_indices(
    sample_predictors,
    features
):

    invalid = sample_predictors.copy()

    invalid.index = [0, 0, 1, 2]

    with pytest.raises(ValueError):

        validate_preprocessing_input(
            invalid,
            features
        )

def test_valid_matrix():

    matrix = np.ones(
        (4, 7),
        dtype=np.float32
    )

    validate_transformed_matrix(
        matrix, 4, 7, "logistic"
    )


def test_invalid_matrix_shape():

    matrix = np.ones(
        (4, 6),
        dtype=np.float32
    )

    with pytest.raises(ValueError):

        validate_transformed_matrix(
            matrix, 4, 7, "logistic"
        )


def test_invalid_matrix_dtype():

    matrix = np.ones(
        (4, 7),
        dtype=np.float64
    )

    with pytest.raises(ValueError):

        validate_transformed_matrix(
            matrix, 4, 7, "logistic"
        )


def test_infinite_matrix():

    matrix = np.array(
        [[np.inf]],
        dtype=np.float32
    )

    with pytest.raises(ValueError):

        validate_transformed_matrix(
            matrix, 1, 1, "xgboost"
        )


def test_logistic_missing_values():

    matrix = np.array(
        [[np.nan]],
        dtype=np.float32
    )

    with pytest.raises(ValueError):

        validate_transformed_matrix(
            matrix, 1, 1, "logistic"
        )

def test_xgboost_missing_values():

    matrix = np.array(
        [[np.nan]],
        dtype=np.float32
    )

    validate_transformed_matrix(
        matrix, 1, 1, "xgboost"
    )


def test_float32_conversion():

    result = convert_to_float32(
        [1., 2., 3.]
    )

    assert result.dtype == np.float32


def test_float32_preserves_nan():

    result = convert_to_float32(
        [1., np.nan]
    )

    assert np.isnan(result[1])


def test_float32_overflow():

    with pytest.raises(ValueError):

        convert_to_float32(
            [1e100]
        )


def test_float32_rejects_infinity():

    with pytest.raises(ValueError):

        convert_to_float32(
            [np.inf]
        )
def test_transform_rejects_unfitted_pipeline(
    sample_predictors,
    features
):

    from sklearn.exceptions import NotFittedError

    from src.preprocessing import (
        create_preprocessing_pipeline
    )

    pipeline = create_preprocessing_pipeline(
        feature_columns=features,
        model_type="logistic"
    )

    with pytest.raises(NotFittedError):

        transform_model_partition(
            pipeline,
            sample_predictors,
            model_type="logistic"
        )