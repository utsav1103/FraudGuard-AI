import numpy as np
import pandas as pd
import pytest

from src.feature_engineering import (
    create_financial_features
)


@pytest.fixture
def sample_transactions():

    return pd.DataFrame({

        "type": [
            "TRANSFER",
            "CASH_OUT",
            "TRANSFER",
            "PAYMENT",
            "TRANSFER"
        ],

        "amount": [
            1000.0,
            500.0,
            2000.0,
            100.0,
            0.0
        ],

        "oldbalanceOrg": [
            1000.0,
            2000.0,
            1000.0,
            0.0,
            0.0
        ]

    })


def test_feature_shape(sample_transactions):

    features = create_financial_features(
        sample_transactions
    )

    assert features.shape == (5, 9)


def test_full_balance_transfer(sample_transactions):

    features = create_financial_features(
        sample_transactions
    )

    assert features.loc[0, "full_balance_transfer"] == 1

    assert features.loc[1, "full_balance_transfer"] == 0

    assert features.loc[4, "full_balance_transfer"] == 0


def test_amount_balance_ratio(sample_transactions):

    features = create_financial_features(
        sample_transactions
    )

    assert features.loc[0, "amount_balance_ratio"] == 1.0

    assert features.loc[1, "amount_balance_ratio"] == 0.25

    assert features.loc[2, "amount_balance_ratio"] == 2.0


def test_zero_balance_ratio(sample_transactions):

    features = create_financial_features(
        sample_transactions
    )

    assert np.isnan(
        features.loc[3, "amount_balance_ratio"]
    )


def test_amount_exceeds_balance(sample_transactions):

    features = create_financial_features(
        sample_transactions
    )

    assert features.loc[2, "amount_exceeds_balance"] == 1

    assert features.loc[3, "amount_exceeds_balance"] == 0


def test_zero_amount(sample_transactions):

    features = create_financial_features(
        sample_transactions
    )

    assert features.loc[4, "zero_amount"] == 1

    assert features.loc[4, "log_amount"] == 0.0


def test_expected_sender_balance(sample_transactions):

    features = create_financial_features(
        sample_transactions
    )

    assert features.loc[0, "expected_sender_balance"] == 0

    assert features.loc[2, "expected_sender_balance"] == -1000

    assert np.isnan(
        features.loc[3, "expected_sender_balance"]
    )


def test_original_dataframe_unchanged(
    sample_transactions
):

    original = sample_transactions.copy(deep=True)

    create_financial_features(sample_transactions)

    pd.testing.assert_frame_equal(
        original,
        sample_transactions
    )


def test_missing_required_column(
    sample_transactions
):

    invalid_df = sample_transactions.drop(
        columns=["amount"]
    )

    with pytest.raises(
        ValueError,
        match="Missing required columns"
    ):

        create_financial_features(invalid_df)

from src.feature_engineering import (
    create_account_features
)


@pytest.fixture
def sample_accounts():

    return pd.DataFrame({

        "nameOrig": [
            "C100",
            "C200",
            "C300",
            "C400"
        ],

        "nameDest": [
            "C101",
            "M201",
            "C300",
            "C401"
        ],

        "oldbalanceDest": [
            5000.0,
            0.0,
            1000.0,
            0.0
        ]

    })


def test_account_feature_shape(sample_accounts):

    features = create_account_features(
        sample_accounts
    )

    assert features.shape == (4, 7)


def test_receiver_account_type(sample_accounts):

    features = create_account_features(
        sample_accounts
    )

    assert features.loc[0, "receiver_is_customer"] == 1

    assert features.loc[1, "receiver_is_merchant"] == 1

    assert features.loc[1, "receiver_is_customer"] == 0


def test_same_account(sample_accounts):

    features = create_account_features(
        sample_accounts
    )

    assert features.loc[2, "same_account"] == 1

    assert features.loc[0, "same_account"] == 0


def test_merchant_balance_unavailable(sample_accounts):

    features = create_account_features(
        sample_accounts
    )

    assert features.loc[
        1, "receiver_balance_unavailable"
    ] == 1

    assert np.isnan(
        features.loc[1, "log_receiver_balance"]
    )


def test_zero_customer_balance(sample_accounts):

    features = create_account_features(
        sample_accounts
    )

    assert features.loc[3, "zero_receiver_balance"] == 1

    assert features.loc[3, "log_receiver_balance"] == 0

    assert features.loc[1, "zero_receiver_balance"] == 0


def test_log_receiver_balance(sample_accounts):

    features = create_account_features(
        sample_accounts
    )

    assert np.isclose(
        features.loc[0, "log_receiver_balance"],
        np.log1p(5000)
    )


def test_invalid_account_type(sample_accounts):

    invalid_df = sample_accounts.copy()

    invalid_df.loc[0, "nameDest"] = "X100"

    with pytest.raises(
        ValueError,
        match="Invalid receiver account type"
    ):

        create_account_features(invalid_df)


def test_account_missing_column(sample_accounts):

    invalid_df = sample_accounts.drop(
        columns=["nameDest"]
    )

    with pytest.raises(
        ValueError,
        match="Missing required columns"
    ):

        create_account_features(invalid_df)


def test_account_dataframe_unchanged(sample_accounts):

    original = sample_accounts.copy(deep=True)

    create_account_features(sample_accounts)

    pd.testing.assert_frame_equal(
        original,
        sample_accounts
    )

from src.feature_engineering import (
    create_time_features
)


@pytest.fixture
def sample_time_steps():

    return pd.DataFrame({

        "step": [
            1, 7, 13, 19,
            24, 25, 26, 743
        ]

    })


def test_time_feature_shape(sample_time_steps):

    features = create_time_features(
        sample_time_steps
    )

    assert features.shape == (8, 8)


def test_transaction_day(sample_time_steps):

    features = create_time_features(
        sample_time_steps
    )

    assert features.loc[0, "transaction_day"] == 1

    assert features.loc[5, "transaction_day"] == 2

    assert features.loc[7, "transaction_day"] == 31


def test_transaction_hour(sample_time_steps):

    features = create_time_features(
        sample_time_steps
    )

    assert features.loc[0, "transaction_hour"] == 0

    assert features.loc[4, "transaction_hour"] == 23

    assert features.loc[5, "transaction_hour"] == 0


def test_cyclical_encoding(sample_time_steps):

    features = create_time_features(
        sample_time_steps
    )

    assert np.isclose(
        features.loc[0, "hour_sin"], 0
    )

    assert np.isclose(
        features.loc[0, "hour_cos"], 1
    )

    assert np.isclose(
        features.loc[1, "hour_sin"], 1
    )

    assert np.isclose(
        features.loc[2, "hour_cos"], -1
    )


def test_unit_circle(sample_time_steps):

    features = create_time_features(
        sample_time_steps
    )

    result = (
        features["hour_sin"] ** 2
        + features["hour_cos"] ** 2
    )

    assert np.allclose(
        result, 1.0, atol=1e-6
    )


def test_time_period_categories(sample_time_steps):

    features = create_time_features(
        sample_time_steps
    )

    assert features.loc[0, "is_night"] == 1

    assert features.loc[1, "is_morning"] == 1

    assert features.loc[2, "is_afternoon"] == 1

    assert features.loc[3, "is_evening"] == 1

    period_columns = [
        "is_night",
        "is_morning",
        "is_afternoon",
        "is_evening"
    ]

    assert (
        features[period_columns].sum(axis=1) == 1
    ).all()


def test_invalid_step():

    invalid_df = pd.DataFrame({
        "step": [0, -1, 5]
    })

    with pytest.raises(
        ValueError,
        match="Transaction step must be positive"
    ):

        create_time_features(invalid_df)


def test_missing_step_column():

    invalid_df = pd.DataFrame({
        "amount": [100, 200]
    })

    with pytest.raises(
        ValueError,
        match="Missing required column"
    ):

        create_time_features(invalid_df)


def test_time_dataframe_unchanged(
    sample_time_steps
):

    original = sample_time_steps.copy(deep=True)

    create_time_features(sample_time_steps)

    pd.testing.assert_frame_equal(
        original,
        sample_time_steps
    )

from src.feature_engineering import (
    create_historical_count_features
)


@pytest.fixture
def sample_history():

    return pd.DataFrame({

        "step": [1, 1, 2, 2, 3, 3, 5, 8],

        "nameDest": [
            "C100", "C100",
            "C100", "C100",
            "C100", "C200",
            "C200", "C100"
        ]

    })


def test_historical_feature_shape(sample_history):

    features = create_historical_count_features(
        sample_history,
        "nameDest"
    )

    assert features.shape == (8, 2)


def test_historical_counts(sample_history):

    features = create_historical_count_features(
        sample_history,
        "nameDest"
    )

    assert features[
        "receiver_previous_txn_count"
    ].tolist() == [0, 0, 2, 2, 4, 0, 1, 5]


def test_same_hour_exclusion(sample_history):

    features = create_historical_count_features(
        sample_history,
        "nameDest"
    )

    assert features.loc[
        0, "receiver_previous_txn_count"
    ] == 0

    assert features.loc[
        1, "receiver_previous_txn_count"
    ] == 0


def test_new_receiver_indicator(sample_history):

    features = create_historical_count_features(
        sample_history,
        "nameDest"
    )

    assert features[
        "is_new_receiver"
    ].tolist() == [1, 1, 0, 0, 0, 1, 0, 0]


def test_historical_future_leakage(sample_history):

    original_features = (
        create_historical_count_features(
            sample_history,
            "nameDest"
        )
    )

    future = pd.DataFrame({

        "step": [10, 11],

        "nameDest": ["C100", "C200"]

    })

    extended = pd.concat(
        [sample_history, future],
        ignore_index=True
    )

    extended_features = (
        create_historical_count_features(
            extended,
            "nameDest"
        )
    )

    pd.testing.assert_frame_equal(

        original_features.reset_index(drop=True),

        extended_features.iloc[
            :len(sample_history)
        ].reset_index(drop=True)

    )


def test_historical_unsorted_input(sample_history):

    shuffled = sample_history.sample(
        frac=1,
        random_state=42
    )

    original_features = (
        create_historical_count_features(
            sample_history,
            "nameDest"
        )
    )

    shuffled_features = (
        create_historical_count_features(
            shuffled,
            "nameDest"
        )
    )

    pd.testing.assert_frame_equal(

        original_features.sort_index(),

        shuffled_features.sort_index()

    )


def test_historical_invalid_account(sample_history):

    with pytest.raises(
        ValueError,
        match="Unsupported account column"
    ):

        create_historical_count_features(
            sample_history,
            "invalid_account"
        )


def test_historical_dataframe_unchanged(sample_history):

    original = sample_history.copy(deep=True)

    create_historical_count_features(
        sample_history,
        "nameDest"
    )

    pd.testing.assert_frame_equal(
        original,
        sample_history
    )

from src.feature_engineering import (
    create_historical_amount_features
)


@pytest.fixture
def sample_amount_history():

    return pd.DataFrame({

        "step": [
            1, 1, 2, 2,
            3, 3, 5, 8
        ],

        "nameDest": [
            "C100", "C100",
            "C100", "C100",
            "C100", "C200",
            "C200", "C100"
        ],

        "amount": [
            500.0,
            700.0,
            900.0,
            400.0,
            300.0,
            600.0,
            1000.0,
            200.0
        ]

    })


def test_historical_amount_shape(
    sample_amount_history
):

    features = create_historical_amount_features(
        sample_amount_history,
        "nameDest"
    )

    assert features.shape == (8, 4)


def test_historical_total_amount(
    sample_amount_history
):

    features = create_historical_amount_features(
        sample_amount_history,
        "nameDest"
    )

    assert features[
        "receiver_previous_total_amount"
    ].tolist() == [
        0, 0, 1200, 1200,
        2500, 0, 600, 2800
    ]


def test_historical_average_amount(
    sample_amount_history
):

    features = create_historical_amount_features(
        sample_amount_history,
        "nameDest"
    )

    expected = [
        np.nan,
        np.nan,
        600,
        600,
        625,
        np.nan,
        600,
        560
    ]

    np.testing.assert_allclose(

        features[
            "receiver_previous_avg_amount"
        ],

        expected,

        equal_nan=True

    )


def test_historical_amount_ratio(
    sample_amount_history
):

    features = create_historical_amount_features(
        sample_amount_history,
        "nameDest"
    )

    assert np.isclose(

        features.loc[
            2,
            "receiver_amount_to_history_ratio"
        ],

        1.5

    )


def test_historical_amount_deviation(
    sample_amount_history
):

    features = create_historical_amount_features(
        sample_amount_history,
        "nameDest"
    )

    assert features.loc[
        2,
        "receiver_amount_deviation"
    ] == 300

    assert features.loc[
        3,
        "receiver_amount_deviation"
    ] == -200


def test_historical_amount_no_history(
    sample_amount_history
):

    features = create_historical_amount_features(
        sample_amount_history,
        "nameDest"
    )

    assert features.loc[
        0,
        "receiver_previous_total_amount"
    ] == 0

    assert np.isnan(

        features.loc[
            0,
            "receiver_previous_avg_amount"
        ]

    )


def test_historical_zero_average():

    data = pd.DataFrame({

        "step": [1, 2],

        "nameDest": ["C100", "C100"],

        "amount": [0.0, 500.0]

    })

    features = create_historical_amount_features(
        data,
        "nameDest"
    )

    assert features.loc[
        1,
        "receiver_previous_avg_amount"
    ] == 0

    assert np.isnan(

        features.loc[
            1,
            "receiver_amount_to_history_ratio"
        ]

    )

    assert features.loc[
        1,
        "receiver_amount_deviation"
    ] == 500


def test_historical_amount_future_leakage(
    sample_amount_history
):

    original = create_historical_amount_features(
        sample_amount_history,
        "nameDest"
    )

    future = pd.DataFrame({

        "step": [10, 11],

        "nameDest": ["C100", "C200"],

        "amount": [5000.0, 7000.0]

    })

    extended = pd.concat(

        [sample_amount_history, future],

        ignore_index=True

    )

    extended_features = (
        create_historical_amount_features(
            extended,
            "nameDest"
        )
    )

    pd.testing.assert_frame_equal(

        original.reset_index(drop=True),

        extended_features.iloc[
            :len(sample_amount_history)
        ].reset_index(drop=True)

    )


def test_historical_amount_unsorted(
    sample_amount_history
):

    shuffled = sample_amount_history.sample(
        frac=1,
        random_state=42
    )

    original_features = (
        create_historical_amount_features(
            sample_amount_history,
            "nameDest"
        )
    )

    shuffled_features = (
        create_historical_amount_features(
            shuffled,
            "nameDest"
        )
    )

    pd.testing.assert_frame_equal(

        original_features.sort_index(),

        shuffled_features.sort_index()

    )


def test_historical_amount_negative(
    sample_amount_history
):

    invalid = sample_amount_history.copy()

    invalid.loc[0, "amount"] = -100

    with pytest.raises(
        ValueError,
        match="Transaction amount cannot be negative"
    ):

        create_historical_amount_features(
            invalid,
            "nameDest"
        )


def test_historical_amount_dataframe_unchanged(
    sample_amount_history
):

    original = sample_amount_history.copy(
        deep=True
    )

    create_historical_amount_features(
        sample_amount_history,
        "nameDest"
    )

    pd.testing.assert_frame_equal(

        original,

        sample_amount_history

    )

from src.feature_engineering import (
    create_rolling_velocity_features
)


@pytest.fixture
def sample_rolling_history():

    return pd.DataFrame({

        "step": [
            1, 1, 2, 3, 8,
            24, 25, 25, 26, 30
        ],

        "nameDest": [
            "C100", "C100", "C100",
            "C200", "C100", "C100",
            "C100", "C100", "C200",
            "C100"
        ],

        "amount": [
            500.0, 700.0, 900.0,
            600.0, 300.0, 400.0,
            800.0, 200.0, 1000.0,
            500.0
        ]

    })


def test_rolling_feature_shape(
    sample_rolling_history
):

    features = create_rolling_velocity_features(
        sample_rolling_history,
        "nameDest"
    )

    assert features.shape == (10, 6)


def test_rolling_one_hour_count(
    sample_rolling_history
):

    features = create_rolling_velocity_features(
        sample_rolling_history,
        "nameDest"
    )

    assert features[
        "receiver_txn_count_1h"
    ].tolist() == [
        0, 0, 2, 0, 0,
        0, 1, 1, 0, 0
    ]


def test_rolling_24_hour_count(
    sample_rolling_history
):

    features = create_rolling_velocity_features(
        sample_rolling_history,
        "nameDest"
    )

    assert features[
        "receiver_txn_count_24h"
    ].tolist() == [
        0, 0, 2, 0, 3,
        4, 5, 5, 1, 4
    ]


def test_rolling_amounts(
    sample_rolling_history
):

    features = create_rolling_velocity_features(
        sample_rolling_history,
        "nameDest"
    )

    np.testing.assert_allclose(

        features["receiver_total_amount_24h"],

        [
            0, 0, 1200, 0, 2100,
            2400, 2800, 2800, 600, 1700
        ]

    )


def test_rolling_average(
    sample_rolling_history
):

    features = create_rolling_velocity_features(
        sample_rolling_history,
        "nameDest"
    )

    assert np.isclose(
        features.loc[6, "receiver_avg_amount_24h"],
        560
    )

    assert np.isnan(
        features.loc[0, "receiver_avg_amount_24h"]
    )


def test_rolling_same_hour_exclusion(
    sample_rolling_history
):

    features = create_rolling_velocity_features(
        sample_rolling_history,
        "nameDest"
    )

    np.testing.assert_allclose(

        features.iloc[6].to_numpy(),

        features.iloc[7].to_numpy(),

        equal_nan=True

    )


def test_rolling_future_leakage(
    sample_rolling_history
):

    original = create_rolling_velocity_features(
        sample_rolling_history,
        "nameDest"
    )

    future = pd.DataFrame({

        "step": [31, 32],

        "nameDest": ["C100", "C200"],

        "amount": [5000.0, 10000.0]

    })

    extended = pd.concat(
        [sample_rolling_history, future],
        ignore_index=True
    )

    extended_features = (
        create_rolling_velocity_features(
            extended,
            "nameDest"
        )
    )

    pd.testing.assert_frame_equal(

        original,

        extended_features.iloc[:len(original)]

    )


def test_rolling_unsorted_input(
    sample_rolling_history
):

    original = create_rolling_velocity_features(
        sample_rolling_history,
        "nameDest"
    )

    shuffled = sample_rolling_history.sample(
        frac=1,
        random_state=42
    )

    shuffled_features = (
        create_rolling_velocity_features(
            shuffled,
            "nameDest"
        )
    )

    pd.testing.assert_frame_equal(

        original.sort_index(),

        shuffled_features.sort_index()

    )


def test_rolling_dataframe_unchanged(
    sample_rolling_history
):

    original = sample_rolling_history.copy(
        deep=True
    )

    create_rolling_velocity_features(
        sample_rolling_history,
        "nameDest"
    )

    pd.testing.assert_frame_equal(
        original,
        sample_rolling_history
    )


def test_rolling_brute_force(
    sample_rolling_history
):

    data = sample_rolling_history

    features = create_rolling_velocity_features(
        data,
        "nameDest"
    )

    for i, row in data.iterrows():

        for window in [1, 24]:

            history = data.loc[

                (data["nameDest"] == row["nameDest"])

                & (
                    data["step"]
                    >= row["step"] - window
                )

                & (
                    data["step"]
                    < row["step"]
                )

            ]

            assert features.loc[
                i, f"receiver_txn_count_{window}h"
            ] == len(history)

            assert np.isclose(

                features.loc[
                    i,
                    f"receiver_total_amount_{window}h"
                ],

                history["amount"].sum()

            )

            assert np.isclose(

                features.loc[
                    i,
                    f"receiver_avg_amount_{window}h"
                ],

                history["amount"].mean(),

                equal_nan=True

            )

from src.feature_engineering import (
    create_recency_features,
    create_activity_concentration_features
)


def test_recency_feature_shape(sample_rolling_history):

    features = create_recency_features(
        sample_rolling_history,
        "nameDest"
    )

    assert features.shape == (10, 2)


def test_recency_values(sample_rolling_history):

    features = create_recency_features(
        sample_rolling_history,
        "nameDest"
    )

    expected = [
        np.nan, np.nan, 1, np.nan, 6,
        16, 1, 1, 23, 5
    ]

    np.testing.assert_allclose(

        features["receiver_hours_since_last_txn"],

        expected,

        equal_nan=True

    )


def test_observed_account_age(sample_rolling_history):

    features = create_recency_features(
        sample_rolling_history,
        "nameDest"
    )

    assert features[
        "receiver_observed_age_hours"
    ].tolist() == [
        0, 0, 1, 0, 7,
        23, 24, 24, 23, 29
    ]


def test_recency_same_hour(sample_rolling_history):

    features = create_recency_features(
        sample_rolling_history,
        "nameDest"
    )

    np.testing.assert_allclose(

        features.iloc[6].to_numpy(),

        features.iloc[7].to_numpy(),

        equal_nan=True

    )


def test_recency_future_leakage(sample_rolling_history):

    original = create_recency_features(
        sample_rolling_history,
        "nameDest"
    )

    future = pd.DataFrame({

        "step": [35, 40],

        "nameDest": ["C100", "C200"],

        "amount": [5000.0, 10000.0]

    })

    extended = pd.concat(
        [sample_rolling_history, future],
        ignore_index=True
    )

    extended_features = create_recency_features(
        extended,
        "nameDest"
    )

    pd.testing.assert_frame_equal(

        original,

        extended_features.iloc[:len(original)]

    )


def test_recency_unsorted_input(sample_rolling_history):

    shuffled = sample_rolling_history.sample(
        frac=1,
        random_state=42
    )

    original = create_recency_features(
        sample_rolling_history,
        "nameDest"
    )

    shuffled_features = create_recency_features(
        shuffled,
        "nameDest"
    )

    pd.testing.assert_frame_equal(

        original.sort_index(),

        shuffled_features.sort_index()

    )


def test_recency_dataframe_unchanged(sample_rolling_history):

    original = sample_rolling_history.copy(deep=True)

    create_recency_features(
        sample_rolling_history,
        "nameDest"
    )

    pd.testing.assert_frame_equal(
        original,
        sample_rolling_history
    )


@pytest.fixture
def sample_concentration():

    return pd.DataFrame({

        "receiver_previous_txn_count": [
            100, 1000, 10, 0
        ],

        "receiver_txn_count_1h": [
            20, 5, 2, 0
        ],

        "receiver_txn_count_24h": [
            80, 80, 8, 0
        ]

    })


def test_concentration_shape(sample_concentration):

    features = create_activity_concentration_features(
        sample_concentration
    )

    assert features.shape == (4, 2)


def test_concentration_values(sample_concentration):

    features = create_activity_concentration_features(
        sample_concentration
    )

    np.testing.assert_allclose(

        features["receiver_activity_concentration_1h"],

        [0.2, 0.005, 0.2, np.nan],

        equal_nan=True

    )

    np.testing.assert_allclose(

        features["receiver_activity_concentration_24h"],

        [0.8, 0.08, 0.8, np.nan],

        equal_nan=True

    )


def test_concentration_no_history(sample_concentration):

    features = create_activity_concentration_features(
        sample_concentration
    )

    assert features.iloc[3].isna().all()


def test_concentration_invalid_order(sample_concentration):

    invalid = sample_concentration.copy()

    invalid.loc[0, "receiver_txn_count_1h"] = 90

    with pytest.raises(
        ValueError,
        match="Invalid rolling count order"
    ):

        create_activity_concentration_features(invalid)


def test_concentration_dataframe_unchanged(
    sample_concentration
):

    original = sample_concentration.copy(deep=True)

    create_activity_concentration_features(
        sample_concentration
    )

    pd.testing.assert_frame_equal(
        original,
        sample_concentration
    )

from src.feature_engineering import (
    create_receiver_history_features
)


def test_consolidated_shape(sample_rolling_history):

    features = create_receiver_history_features(
        sample_rolling_history
    )

    assert features.shape == (10, 16)


def test_consolidated_previous_counts(
    sample_rolling_history
):

    features = create_receiver_history_features(
        sample_rolling_history
    )

    assert features[
        "receiver_previous_txn_count"
    ].tolist() == [
        0, 0, 2, 0, 3, 4, 5, 5, 1, 7
    ]


def test_consolidated_previous_amounts(
    sample_rolling_history
):

    features = create_receiver_history_features(
        sample_rolling_history
    )

    np.testing.assert_allclose(
        features["receiver_previous_total_amount"],
        [0, 0, 1200, 0, 2100, 2400,
         2800, 2800, 600, 3800]
    )


def test_consolidated_rolling_counts(
    sample_rolling_history
):

    features = create_receiver_history_features(
        sample_rolling_history
    )

    assert features[
        "receiver_txn_count_1h"
    ].tolist() == [
        0, 0, 2, 0, 0, 0, 1, 1, 0, 0
    ]

    assert features[
        "receiver_txn_count_24h"
    ].tolist() == [
        0, 0, 2, 0, 3, 4, 5, 5, 1, 4
    ]


def test_consolidated_recency(
    sample_rolling_history
):

    features = create_receiver_history_features(
        sample_rolling_history
    )

    np.testing.assert_allclose(
        features["receiver_hours_since_last_txn"],
        [np.nan, np.nan, 1, np.nan, 6,
         16, 1, 1, 23, 5],
        equal_nan=True
    )


def test_consolidated_future_leakage(
    sample_rolling_history
):

    original = create_receiver_history_features(
        sample_rolling_history
    )

    future = pd.DataFrame({
        "step": [40, 50],
        "nameDest": ["C100", "C200"],
        "amount": [5000.0, 10000.0]
    })

    extended = pd.concat(
        [sample_rolling_history, future],
        ignore_index=True
    )

    extended_features = (
        create_receiver_history_features(extended)
    )

    pd.testing.assert_frame_equal(
        original,
        extended_features.iloc[:len(original)]
    )


def test_consolidated_unsorted_input(
    sample_rolling_history
):

    shuffled = sample_rolling_history.sample(
        frac=1,
        random_state=42
    )

    original = create_receiver_history_features(
        sample_rolling_history
    )

    shuffled_features = (
        create_receiver_history_features(shuffled)
    )

    pd.testing.assert_frame_equal(
        original.sort_index(),
        shuffled_features.sort_index()
    )


def test_consolidated_original_unchanged(
    sample_rolling_history
):

    original = sample_rolling_history.copy(
        deep=True
    )

    create_receiver_history_features(
        sample_rolling_history
    )

    pd.testing.assert_frame_equal(
        original,
        sample_rolling_history
    )


def test_consolidated_missing_column(
    sample_rolling_history
):

    invalid = sample_rolling_history.drop(
        columns=["amount"]
    )

    with pytest.raises(
        ValueError,
        match="Missing required columns"
    ):

        create_receiver_history_features(invalid)


def test_consolidated_negative_amount(
    sample_rolling_history
):

    invalid = sample_rolling_history.copy()

    invalid.loc[0, "amount"] = -500

    with pytest.raises(
        ValueError,
        match="Negative transaction amounts"
    ):

        create_receiver_history_features(invalid)


def test_consolidated_zero_history_amount():

    sample = pd.DataFrame({
        "step": [1, 2],
        "nameDest": ["C100", "C100"],
        "amount": [0.0, 500.0]
    })

    features = create_receiver_history_features(
        sample
    )

    assert features.loc[
        1, "receiver_previous_avg_amount"
    ] == 0

    assert np.isnan(
        features.loc[
            1, "receiver_amount_to_history_ratio"
        ]
    )

    assert features.loc[
        1, "receiver_amount_deviation"
    ] == 500


def test_consolidated_optimized_dtypes(
    sample_rolling_history
):

    features = create_receiver_history_features(
        sample_rolling_history
    )

    expected = {
        "receiver_previous_txn_count": "int32",
        "is_new_receiver": "int8",
        "receiver_previous_total_amount": "float64",
        "receiver_hours_since_last_txn": "float32",
        "receiver_observed_age_hours": "int16",
        "receiver_activity_concentration_1h": "float32",
        "receiver_activity_concentration_24h": "float32"
    }

    for column, dtype in expected.items():

        assert str(features[column].dtype) == dtype

def test_consolidated_amount_cancellation():

    sample = pd.DataFrame({

        "step": [1, 2],

        "nameDest": ["C100", "C100"],

        "amount": [1.0, 1e16]

    })

    features = create_receiver_history_features(
        sample
    )

    assert features.loc[
        1, "receiver_previous_total_amount"
    ] == 1.0

    assert features.loc[
        1, "receiver_previous_avg_amount"
    ] == 1.0

from src.feature_engineering import create_all_features


@pytest.fixture
def unified_test_data():

    return pd.DataFrame({

        "step": [1, 1, 2, 25],

        "type": [
            "TRANSFER",
            "PAYMENT",
            "CASH_OUT",
            "TRANSFER"
        ],

        "amount": [500., 100., 300., 700.],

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


def test_unified_feature_shape(unified_test_data):

    features = create_all_features(
        unified_test_data
    )

    assert features.shape == (4, 40)


def test_unified_unique_columns(unified_test_data):

    features = create_all_features(
        unified_test_data
    )

    assert features.columns.is_unique


def test_unified_index_preservation(unified_test_data):

    sample = unified_test_data.copy()

    sample.index = [10, 20, 30, 40]

    features = create_all_features(sample)

    assert features.index.equals(sample.index)


def test_unified_no_prohibited_columns(unified_test_data):

    from configs.settings import EXCLUDED_MODEL_COLUMNS

    features = create_all_features(
        unified_test_data
    )

    assert not (
        set(features.columns)
        &
        set(EXCLUDED_MODEL_COLUMNS)
    )


def test_unified_target_independence(unified_test_data):

    original = create_all_features(
        unified_test_data
    )

    modified = unified_test_data.copy()

    modified["isFraud"] = 1 - modified["isFraud"]

    modified["isFlaggedFraud"] = 1

    result = create_all_features(modified)

    pd.testing.assert_frame_equal(original, result)


def test_unified_post_balance_independence(
    unified_test_data
):

    original = create_all_features(
        unified_test_data
    )

    modified = unified_test_data.copy()

    modified["newbalanceOrig"] = 999999.0

    modified["newbalanceDest"] = 999999.0

    result = create_all_features(modified)

    pd.testing.assert_frame_equal(original, result)


def test_unified_future_independence(unified_test_data):

    earlier = create_all_features(
        unified_test_data.iloc[:3]
    )

    extended = create_all_features(
        unified_test_data
    )

    pd.testing.assert_frame_equal(
        earlier,
        extended.iloc[:3]
    )


def test_unified_input_unchanged(unified_test_data):

    original = unified_test_data.copy(deep=True)

    create_all_features(unified_test_data)

    pd.testing.assert_frame_equal(
        original,
        unified_test_data
    )


def test_unified_duplicate_index(unified_test_data):

    sample = unified_test_data.copy()

    sample.index = [0, 0, 1, 2]

    with pytest.raises(
        ValueError,
        match="Transaction index must be unique"
    ):

        create_all_features(sample)


def test_unified_empty_dataset(unified_test_data):

    with pytest.raises(
        ValueError,
        match="Dataset is empty"
    ):

        create_all_features(
            unified_test_data.iloc[:0]
        )