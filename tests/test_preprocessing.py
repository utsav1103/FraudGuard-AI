import pytest
from sklearn.preprocessing import RobustScaler
from src.preprocessing import get_model_feature_sets


def test_baseline_feature_set():

    result = get_model_feature_sets([
        "log_amount",
        "hour_sin"
    ])

    assert result["baseline"] == [
        "type",
        "amount",
        "oldbalanceOrg"
    ]


def test_enhanced_feature_set():

    result = get_model_feature_sets([
        "log_amount",
        "hour_sin"
    ])

    assert "log_amount" in result["enhanced"]

    assert "hour_sin" in result["enhanced"]


def test_structural_exclusions():

    result = get_model_feature_sets([
        "sender_is_customer",
        "same_account",
        "transaction_day",
        "log_amount"
    ])

    assert "sender_is_customer" not in result["enhanced"]

    assert "same_account" not in result["enhanced"]

    assert "transaction_day" not in result["enhanced"]


def test_ablation_feature_set():

    result = get_model_feature_sets([
        "full_balance_transfer",
        "amount_balance_ratio",
        "log_amount"
    ])

    assert "full_balance_transfer" not in result["ablation"]

    assert "amount_balance_ratio" not in result["ablation"]

    assert "oldbalanceOrg" not in result["ablation"]

    assert "log_amount" in result["ablation"]


def test_prohibited_feature():

    with pytest.raises(ValueError):

        get_model_feature_sets([
            "log_amount",
            "isFraud"
        ])


def test_duplicate_feature():

    with pytest.raises(ValueError):

        get_model_feature_sets([
            "log_amount",
            "log_amount"
        ])


def test_ablation_is_enhanced_subset():

    result = get_model_feature_sets([
        "log_amount",
        "full_balance_transfer",
        "hour_sin"
    ])

    assert set(result["ablation"]).issubset(
        result["enhanced"]
    )


def test_feature_selection_does_not_modify_input():

    columns = [
        "log_amount",
        "hour_sin"
    ]

    original = columns.copy()

    get_model_feature_sets(columns)

    assert columns == original

import numpy as np
import pandas as pd

from scipy.sparse import issparse

from configs.settings import TRANSACTION_TYPES

from src.preprocessing import (
    create_categorical_encoder
)


@pytest.fixture
def categorical_test_data():

    return pd.DataFrame({
        "type": TRANSACTION_TYPES
    })


def test_categorical_encoder_shape(
    categorical_test_data
):

    encoder = create_categorical_encoder(False)

    result = encoder.fit_transform(
        categorical_test_data
    )

    assert result.shape == (5, 5)


def test_categorical_encoder_dtype(
    categorical_test_data
):

    encoder = create_categorical_encoder(False)

    result = encoder.fit_transform(
        categorical_test_data
    )

    assert result.dtype == np.float32


def test_categorical_encoder_values(
    categorical_test_data
):

    encoder = create_categorical_encoder(False)

    result = encoder.fit_transform(
        categorical_test_data
    )

    np.testing.assert_array_equal(
        result,
        np.eye(5, dtype=np.float32)
    )


def test_categorical_encoder_sparse_output(
    categorical_test_data
):

    encoder = create_categorical_encoder(True)

    result = encoder.fit_transform(
        categorical_test_data
    )

    assert issparse(result)


def test_categorical_encoder_unknown_category(
    categorical_test_data
):

    encoder = create_categorical_encoder(False)

    encoder.fit(categorical_test_data)

    unknown = pd.DataFrame({
        "type": ["REFUND"]
    })

    result = encoder.transform(unknown)

    assert result.shape == (1, 5)

    assert result.sum() == 0


def test_categorical_encoder_missing_categories():

    encoder = create_categorical_encoder(False)

    sample = pd.DataFrame({
        "type": ["TRANSFER", "PAYMENT"]
    })

    result = encoder.fit_transform(sample)

    assert result.shape == (2, 5)


def test_categorical_encoder_feature_names(
    categorical_test_data
):

    encoder = create_categorical_encoder(False)

    encoder.fit(categorical_test_data)

    expected = [
        f"type_{category}"
        for category in TRANSACTION_TYPES
    ]

    assert (
        encoder.get_feature_names_out().tolist()
        == expected
    )


def test_categorical_encoder_dense_sparse_equivalence(
    categorical_test_data
):

    dense = create_categorical_encoder(False)

    sparse = create_categorical_encoder(True)

    dense_result = dense.fit_transform(
        categorical_test_data
    )

    sparse_result = sparse.fit_transform(
        categorical_test_data
    )

    np.testing.assert_array_equal(
        dense_result,
        sparse_result.toarray()
    )


def test_categorical_encoder_inverse_transform(
    categorical_test_data
):

    encoder = create_categorical_encoder(False)

    encoded = encoder.fit_transform(
        categorical_test_data
    )

    decoded = encoder.inverse_transform(encoded)

    np.testing.assert_array_equal(
        decoded.ravel(),
        categorical_test_data["type"].to_numpy()
    )


def test_categorical_encoder_input_unchanged(
    categorical_test_data
):

    original = categorical_test_data.copy(deep=True)

    encoder = create_categorical_encoder()

    encoder.fit_transform(categorical_test_data)

    pd.testing.assert_frame_equal(
        original,
        categorical_test_data
    )

from src.preprocessing import (
    get_preprocessing_groups,
    create_numerical_transformer,
    create_missing_indicator,
    create_bounded_transformer
)


@pytest.fixture
def numerical_test_data():

    return pd.DataFrame({
        "amount": [
            100., 200., 300., 400.
        ],

        "historical_avg": [
            10., np.nan, 30., 40.
        ]
    })


def test_preprocessing_groups():

    columns = [
        "type",
        "amount",
        "is_new_receiver",
        "hour_sin",
        "receiver_activity_concentration_1h"
    ]

    groups = get_preprocessing_groups(columns)

    assert groups["categorical"] == ["type"]

    assert groups["continuous"] == ["amount"]

    assert groups["binary"] == [
        "is_new_receiver"
    ]

    assert groups["cyclical"] == ["hour_sin"]

    assert groups["bounded"] == [
        "receiver_activity_concentration_1h"
    ]


def test_duplicate_preprocessing_features():

    with pytest.raises(ValueError):

        get_preprocessing_groups([
            "amount", "amount"
        ])


def test_logistic_no_missing_values(
    numerical_test_data
):

    transformer = create_numerical_transformer(
        "logistic"
    )

    result = transformer.fit_transform(
        numerical_test_data
    )

    assert np.isfinite(result).all()


def test_logistic_standardization(
    numerical_test_data
):

    transformer = create_numerical_transformer(
        "logistic"
    )

    result = transformer.fit_transform(
        numerical_test_data
    )

    np.testing.assert_allclose(
        result.mean(axis=0),
        [0., 0.],
        atol=1e-7
    )

    np.testing.assert_allclose(
        result.std(axis=0),
        [1., 1.],
        atol=1e-7
    )


def test_random_forest_imputation(
    numerical_test_data
):

    transformer = create_numerical_transformer(
        "random_forest"
    )

    result = transformer.fit_transform(
        numerical_test_data
    )

    assert result[1, 1] == 30.

    np.testing.assert_array_equal(
        result[:, 0],
        numerical_test_data["amount"]
    )


def test_xgboost_passthrough():

    assert create_numerical_transformer(
        "xgboost"
    ) == "passthrough"


def test_robust_scaler():

    transformer = create_numerical_transformer(
        "logistic",
        "robust"
    )

    assert isinstance(
        transformer.named_steps["scaler"],
        RobustScaler
    )


def test_unsupported_model():

    with pytest.raises(ValueError):

        create_numerical_transformer(
            "invalid_model"
        )


def test_unsupported_scaler():

    with pytest.raises(ValueError):

        create_numerical_transformer(
            "logistic",
            "invalid_scaler"
        )


def test_missing_indicator_values(
    numerical_test_data
):

    transformer = create_missing_indicator()

    result = transformer.fit_transform(
        numerical_test_data
    )

    expected = np.array([
        [False, False],
        [False, True],
        [False, False],
        [False, False]
    ])

    np.testing.assert_array_equal(
        result,
        expected
    )


def test_future_missing_indicator():

    transformer = create_missing_indicator()

    transformer.fit(
        pd.DataFrame({
            "amount": [100., 200.]
        })
    )

    result = transformer.transform(
        pd.DataFrame({
            "amount": [np.nan]
        })
    )

    assert result.shape == (1, 1)

    assert result[0, 0]


def test_bounded_imputation():

    transformer = create_bounded_transformer(
        "logistic"
    )

    sample = pd.DataFrame({
        "concentration": [
            0.2, np.nan, 1.0
        ]
    })

    result = transformer.fit_transform(sample)

    np.testing.assert_array_equal(
        result.ravel(),
        [0.2, 0.0, 1.0]
    )


def test_numerical_training_independence():

    transformer = create_numerical_transformer(
        "logistic"
    )

    train = pd.DataFrame({
        "amount": [100., 200., 300.]
    })

    transformer.fit(train)

    original_mean = (
        transformer
        .named_steps["scaler"]
        .mean_
        .copy()
    )

    transformer.transform(
        pd.DataFrame({
            "amount": [1000000.]
        })
    )

    np.testing.assert_array_equal(
        original_mean,

        transformer
        .named_steps["scaler"]
        .mean_
    )


def test_all_missing_feature_preserved():

    transformer = create_numerical_transformer(
        "logistic"
    )

    sample = pd.DataFrame({
        "amount": [100., 200., 300.],

        "historical_avg": [
            np.nan, np.nan, np.nan
        ]
    })

    result = transformer.fit_transform(sample)

    assert result.shape == (3, 2)

    assert np.isfinite(result).all()

import joblib

from src.preprocessing import (
    create_preprocessor,
    create_preprocessing_pipeline,
    convert_to_float32
)


@pytest.fixture
def pipeline_test_data():

    return pd.DataFrame({

        "type": [
            "TRANSFER",
            "PAYMENT",
            "CASH_OUT",
            "CASH_IN"
        ],

        "amount": [
            100., 200., 300., 400.
        ],

        "is_new_receiver": [
            0, 1, 0, 0
        ],

        "receiver_previous_avg_amount": [
            10., np.nan, 30., 40.
        ],

        "hour_sin": [
            0., 0.5, 1., -0.5
        ],

        "receiver_activity_concentration_1h": [
            0.5, np.nan, 1., 0.
        ]
    })


def test_pipeline_logistic_shape(
    pipeline_test_data
):

    pipeline = create_preprocessing_pipeline(
        pipeline_test_data.columns,
        "logistic"
    )

    result = pipeline.fit_transform(
        pipeline_test_data
    )

    assert result.shape == (4, 12)


def test_pipeline_random_forest_shape(
    pipeline_test_data
):

    pipeline = create_preprocessing_pipeline(
        pipeline_test_data.columns,
        "random_forest"
    )

    result = pipeline.fit_transform(
        pipeline_test_data
    )

    assert result.shape == (4, 12)


def test_pipeline_xgboost_shape(
    pipeline_test_data
):

    pipeline = create_preprocessing_pipeline(
        pipeline_test_data.columns,
        "xgboost"
    )

    result = pipeline.fit_transform(
        pipeline_test_data
    )

    assert result.shape == (4, 10)


@pytest.mark.parametrize(
    "model_type",
    ["logistic", "random_forest", "xgboost"]
)
def test_pipeline_float32(
    pipeline_test_data,
    model_type
):

    pipeline = create_preprocessing_pipeline(
        pipeline_test_data.columns,
        model_type
    )

    result = pipeline.fit_transform(
        pipeline_test_data
    )

    assert result.dtype == np.float32


@pytest.mark.parametrize(
    "model_type",
    ["logistic", "random_forest"]
)
def test_pipeline_finite_values(
    pipeline_test_data,
    model_type
):

    pipeline = create_preprocessing_pipeline(
        pipeline_test_data.columns,
        model_type
    )

    result = pipeline.fit_transform(
        pipeline_test_data
    )

    assert np.isfinite(result).all()


def test_pipeline_xgboost_missing_values(
    pipeline_test_data
):

    pipeline = create_preprocessing_pipeline(
        pipeline_test_data.columns,
        "xgboost"
    )

    result = pipeline.fit_transform(
        pipeline_test_data
    )

    assert np.isnan(result).sum() == 2

    assert not np.isinf(result).any()


def test_pipeline_feature_names(
    pipeline_test_data
):

    pipeline = create_preprocessing_pipeline(
        pipeline_test_data.columns
    )

    result = pipeline.fit_transform(
        pipeline_test_data
    )

    names = pipeline.get_feature_names_out()

    assert len(names) == result.shape[1]

    assert len(names) == len(set(names))


def test_pipeline_binary_preservation(
    pipeline_test_data
):

    pipeline = create_preprocessing_pipeline(
        pipeline_test_data.columns
    )

    result = pipeline.fit_transform(
        pipeline_test_data
    )

    names = pipeline.get_feature_names_out()

    index = list(names).index(
        "binary__is_new_receiver"
    )

    np.testing.assert_array_equal(
        result[:, index],
        pipeline_test_data["is_new_receiver"]
    )


def test_pipeline_cyclical_preservation(
    pipeline_test_data
):

    pipeline = create_preprocessing_pipeline(
        pipeline_test_data.columns
    )

    result = pipeline.fit_transform(
        pipeline_test_data
    )

    names = pipeline.get_feature_names_out()

    index = list(names).index(
        "cyclical__hour_sin"
    )

    np.testing.assert_allclose(
        result[:, index],
        pipeline_test_data["hour_sin"]
    )


def test_pipeline_unknown_category(
    pipeline_test_data
):

    pipeline = create_preprocessing_pipeline(
        pipeline_test_data.columns
    )

    pipeline.fit(pipeline_test_data)

    future = pipeline_test_data.iloc[[0]].copy()

    future["type"] = "REFUND"

    result = pipeline.transform(future)

    names = pipeline.get_feature_names_out()

    categorical_indices = [
        i for i, name in enumerate(names)
        if name.startswith("categorical__")
    ]

    assert result[
        :, categorical_indices
    ].sum() == 0


@pytest.mark.parametrize(
    "column",
    [
        "isFraud",
        "newbalanceOrig",
        "newbalanceDest",
        "isFlaggedFraud",
        "nameOrig",
        "nameDest",
        "step",
        "transaction_day"
    ]
)
def test_pipeline_prohibited_features(column):

    with pytest.raises(ValueError):

        create_preprocessor([
            "amount", column
        ])


def test_pipeline_serialization(
    pipeline_test_data,
    tmp_path
):

    pipeline = create_preprocessing_pipeline(
        pipeline_test_data.columns
    )

    expected = pipeline.fit_transform(
        pipeline_test_data
    )

    path = tmp_path / "pipeline.joblib"

    joblib.dump(pipeline, path)

    restored = joblib.load(path)

    actual = restored.transform(
        pipeline_test_data
    )

    np.testing.assert_array_equal(
        expected,
        actual
    )


def test_pipeline_input_unchanged(
    pipeline_test_data
):

    original = pipeline_test_data.copy(deep=True)

    pipeline = create_preprocessing_pipeline(
        pipeline_test_data.columns
    )

    pipeline.fit_transform(
        pipeline_test_data
    )

    pd.testing.assert_frame_equal(
        original,
        pipeline_test_data
    )


def test_pipeline_empty_features():

    with pytest.raises(ValueError):

        create_preprocessor([])


def test_pipeline_extra_columns_dropped(
    pipeline_test_data
):

    pipeline = create_preprocessing_pipeline(
        pipeline_test_data.columns
    )

    pipeline.fit(pipeline_test_data)

    expected = pipeline.transform(
        pipeline_test_data
    )

    extra = pipeline_test_data.assign(
        unused_column=999
    )

    actual = pipeline.transform(extra)

    np.testing.assert_array_equal(
        expected,
        actual
    )


def test_pipeline_training_statistics_unchanged(
    pipeline_test_data
):

    pipeline = create_preprocessing_pipeline(
        pipeline_test_data.columns
    )

    pipeline.fit(pipeline_test_data)

    scaler = (
        pipeline.named_steps["preprocessor"]
        .named_transformers_["continuous"]
        .named_steps["scaler"]
    )

    mean_before = scaler.mean_.copy()

    future = pipeline_test_data.copy()

    future["amount"] = 1000000.

    pipeline.transform(future)

    np.testing.assert_array_equal(
        mean_before,
        scaler.mean_
    )