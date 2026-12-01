import pytest
import pandas as pd

from src.validation import validate_schema
from configs.settings import EXPECTED_COLUMNS


def test_valid_schema():

    df = pd.DataFrame(
        columns=EXPECTED_COLUMNS
    )

    validate_schema(df)


def test_missing_column():

    columns = [
        column
        for column in EXPECTED_COLUMNS
        if column != "amount"
    ]

    df = pd.DataFrame(columns=columns)

    with pytest.raises(
        ValueError,
        match="Missing columns"
    ):

        validate_schema(df)


def test_unexpected_column():

    df = pd.DataFrame(
        columns=EXPECTED_COLUMNS + ["unknown_column"]
    )

    with pytest.raises(
        ValueError,
        match="Unexpected columns"
    ):

        validate_schema(df)

import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    create_all_features
)

from src.preprocessing import (
    get_model_feature_sets
)

from src.validation import (
    validate_master_schema,
    validate_transaction_integrity,
    validate_numerical_features,
    validate_feature_ranges,
    validate_missingness_semantics,
    validate_model_feature_sets,
    validate_master_dataset
)

from configs.settings import MASTER_RAW_COLUMNS

@pytest.fixture
def master_test_data():

    raw = pd.DataFrame({

        "step": [1, 1, 2, 25],

        "type": [
            "TRANSFER",
            "PAYMENT",
            "CASH_OUT",
            "TRANSFER"
        ],

        "amount": [
            500., 100., 300., 700.
        ],

        "nameOrig": [
            "C101", "C102", "C103", "C104"
        ],

        "nameDest": [
            "C200", "M300", "C200", "C200"
        ],

        "oldbalanceOrg": [
            500., 1000., 800., 700.
        ],

        "newbalanceOrig": [
            0., 900., 500., 0.
        ],

        "oldbalanceDest": [
            100., 0., 600., 900.
        ],

        "newbalanceDest": [
            600., 0., 900., 1600.
        ],

        "isFraud": [1, 0, 0, 1],

        "isFlaggedFraud": [0, 0, 0, 0]
    })

    engineered = create_all_features(raw)

    master = pd.concat(
        [
            raw[MASTER_RAW_COLUMNS],
            engineered
        ],
        axis=1
    )

    feature_sets = get_model_feature_sets(
        engineered.columns
    )

    return raw, master, feature_sets

def test_valid_master_dataset(master_test_data):

    raw, master, feature_sets = master_test_data

    results = validate_master_dataset(
        master,
        raw,
        feature_sets
    )

    assert len(results) == 6

    assert all(
        status == "PASSED"
        for status in results.values()
    )


def test_master_missing_column(master_test_data):

    _, master, _ = master_test_data

    invalid = master.drop(columns=["amount"])

    with pytest.raises(ValueError):

        validate_master_schema(invalid)


def test_master_prohibited_column(master_test_data):

    _, master, _ = master_test_data

    invalid = master.assign(
        newbalanceOrig=0
    )

    with pytest.raises(ValueError):

        validate_master_schema(invalid)


def test_master_duplicate_index(master_test_data):

    _, master, _ = master_test_data

    invalid = master.copy()

    invalid.index = [0, 0, 1, 2]

    with pytest.raises(ValueError):

        validate_master_schema(invalid)


def test_master_transaction_loss(master_test_data):

    raw, master, _ = master_test_data

    with pytest.raises(ValueError):

        validate_transaction_integrity(
            master.iloc[:-1],
            raw
        )


def test_master_modified_target(master_test_data):

    raw, master, _ = master_test_data

    invalid = master.copy()

    invalid["isFraud"] = 1 - invalid["isFraud"]

    with pytest.raises(ValueError):

        validate_transaction_integrity(
            invalid,
            raw
        )


def test_master_modified_amount(master_test_data):

    raw, master, _ = master_test_data

    invalid = master.copy()

    invalid.loc[0, "amount"] = 99999.

    with pytest.raises(ValueError):

        validate_transaction_integrity(
            invalid,
            raw
        )


def test_master_infinite_value(master_test_data):

    _, master, _ = master_test_data

    invalid = master.copy()

    invalid.loc[0, "log_amount"] = np.inf

    with pytest.raises(ValueError):

        validate_numerical_features(invalid)


def test_master_unexpected_missing(master_test_data):

    _, master, _ = master_test_data

    invalid = master.copy()

    invalid.loc[0, "amount"] = np.nan

    with pytest.raises(ValueError):

        validate_numerical_features(invalid)


def test_master_invalid_binary(master_test_data):

    _, master, _ = master_test_data

    invalid = master.copy()

    invalid.loc[0, "is_new_receiver"] = 2

    with pytest.raises(ValueError):

        validate_feature_ranges(invalid)


def test_master_invalid_cyclical(master_test_data):

    _, master, _ = master_test_data

    invalid = master.copy()

    invalid.loc[0, "hour_sin"] = 5.

    with pytest.raises(ValueError):

        validate_feature_ranges(invalid)


def test_master_invalid_bounded_ratio(master_test_data):

    _, master, _ = master_test_data

    invalid = master.copy()

    invalid.loc[
        0,
        "receiver_activity_concentration_1h"
    ] = 1.5

    with pytest.raises(ValueError):

        validate_feature_ranges(invalid)


def test_master_incorrect_missingness(master_test_data):

    _, master, _ = master_test_data

    invalid = master.copy()

    invalid.loc[
        0,
        "receiver_previous_avg_amount"
    ] = 100.

    with pytest.raises(ValueError):

        validate_missingness_semantics(invalid)


def test_master_target_leakage(master_test_data):

    _, master, _ = master_test_data

    with pytest.raises(ValueError):

        validate_model_feature_sets(
            master,
            {
                "invalid_model": [
                    "amount",
                    "isFraud"
                ]
            }
        )


def test_master_unavailable_predictor(master_test_data):

    _, master, _ = master_test_data

    with pytest.raises(ValueError):

        validate_model_feature_sets(
            master,
            {
                "invalid_model": [
                    "amount",
                    "unknown_feature"
                ]
            }
        )


def test_master_duplicate_predictor(master_test_data):

    _, master, _ = master_test_data

    with pytest.raises(ValueError):

        validate_model_feature_sets(
            master,
            {
                "invalid_model": [
                    "amount",
                    "amount"
                ]
            }
        )