"""
Feature engineering functions for FraudGuard AI.
"""

import logging

import numpy as np
import pandas as pd

from configs.settings import (
    OUTGOING_TYPES,
    BALANCE_TOLERANCE
)


logger = logging.getLogger(__name__)


def create_financial_features(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Generate financial features using information
    available before transaction approval.

    The original DataFrame is not modified.
    """

    logger.info("Creating financial features.")

    required_columns = [
        "amount",
        "oldbalanceOrg",
        "type"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Extract numerical arrays

    amount = df["amount"].to_numpy(
        dtype=np.float64
    )

    sender_balance = df["oldbalanceOrg"].to_numpy(
        dtype=np.float64
    )

    # Identify outgoing transactions

    outgoing_mask = df["type"].isin(
        OUTGOING_TYPES
    ).to_numpy()

    # Create a separate feature DataFrame

    features = pd.DataFrame(index=df.index)

    # Feature 1: Log transaction amount

    features["log_amount"] = np.log1p(amount)

    # Feature 2: Log sender balance

    features["log_sender_balance"] = np.log1p(
        sender_balance
    )

    # Feature 3: Amount-to-balance ratio

    features["amount_balance_ratio"] = np.divide(
        amount,
        sender_balance,
        out=np.full(len(df), np.nan),
        where=sender_balance > 0
    )

    # Feature 4: Full balance transfer

    features["full_balance_transfer"] = (
        outgoing_mask
        & (sender_balance > 0)
        & np.isclose(
            amount,
            sender_balance,
            atol=BALANCE_TOLERANCE,
            rtol=0
        )
    ).astype("int8")

    # Feature 5: Amount exceeds available balance

    features["amount_exceeds_balance"] = (
        outgoing_mask
        & (amount > sender_balance)
    ).astype("int8")

    # Feature 6: Zero sender balance

    features["zero_sender_balance"] = (
        sender_balance == 0
    ).astype("int8")

    # Feature 7: Zero transaction amount

    features["zero_amount"] = (
        amount == 0
    ).astype("int8")

    # Feature 8: Outgoing transaction

    features["is_outgoing"] = (
        outgoing_mask.astype("int8")
    )

    # Feature 9: Expected sender balance

    features["expected_sender_balance"] = np.where(
        outgoing_mask,
        sender_balance - amount,
        np.nan
    )

    logger.info(
        "Created %s financial features for %s transactions.",
        features.shape[1],
        f"{len(features):,}"
    )

    return features

def create_account_features(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Generate account-based features without using
    raw account identifiers as model inputs.
    """

    logger.info("Creating account-based features.")

    required_columns = [
        "nameOrig",
        "nameDest",
        "oldbalanceDest"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Extract account types

    sender_type = df["nameOrig"].str[0]

    receiver_type = df["nameDest"].str[0]

    # Validate account types

    if not sender_type.isin(["C", "M"]).all():
        raise ValueError("Invalid sender account type.")

    if not receiver_type.isin(["C", "M"]).all():
        raise ValueError("Invalid receiver account type.")

    # Create account masks

    sender_customer = (
        sender_type == "C"
    ).to_numpy(dtype=bool)

    receiver_customer = (
        receiver_type == "C"
    ).to_numpy(dtype=bool)

    receiver_merchant = (
        receiver_type == "M"
    ).to_numpy(dtype=bool)

    receiver_balance = df["oldbalanceDest"].to_numpy(
        dtype=np.float64
    )

    features = pd.DataFrame(index=df.index)

    # Feature 1: Sender is customer

    features["sender_is_customer"] = (
        sender_customer.astype("int8")
    )

    # Feature 2: Receiver is customer

    features["receiver_is_customer"] = (
        receiver_customer.astype("int8")
    )

    # Feature 3: Receiver is merchant

    features["receiver_is_merchant"] = (
        receiver_merchant.astype("int8")
    )

    # Feature 4: Same sender and receiver

    features["same_account"] = (
        df["nameOrig"] == df["nameDest"]
    ).astype("int8")

    # Feature 5: Receiver balance unavailable

    features["receiver_balance_unavailable"] = (
        receiver_merchant.astype("int8")
    )

    # Feature 6: Recorded zero receiver balance

    features["zero_receiver_balance"] = (
        receiver_customer
        & (receiver_balance == 0)
    ).astype("int8")

    # Feature 7: Log receiver balance

    features["log_receiver_balance"] = np.log1p(
        np.where(
            receiver_merchant,
            np.nan,
            receiver_balance
        )
    )

    logger.info(
        "Created %s account features for %s transactions.",
        features.shape[1],
        f"{len(features):,}"
    )

    return features

def create_time_features(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Generate cyclical and time-of-day features
    using the simulated transaction step.
    """

    logger.info("Creating time-based features.")

    if "step" not in df.columns:
        raise ValueError(
            "Missing required column: step"
        )

    # Validate transaction steps

    if df["step"].isna().any():
        raise ValueError(
            "Transaction step contains missing values."
        )

    if not pd.api.types.is_integer_dtype(
        df["step"]
    ):
        raise TypeError(
            "Transaction step must be an integer."
        )

    if (df["step"] < 1).any():
        raise ValueError(
            "Transaction step must be positive."
        )

    # Convert to NumPy array

    step = df["step"].to_numpy(
        dtype=np.int64
    )

    # Extract simulated day and hour

    day = ((step - 1) // 24) + 1

    hour = (step - 1) % 24

    # Prevent integer overflow

    if (day > np.iinfo(np.int16).max).any():
        raise ValueError(
            "Transaction day exceeds supported range."
        )

    # Convert hours into radians

    angle = 2 * np.pi * hour / 24

    features = pd.DataFrame(index=df.index)

    # Feature 1: Transaction day

    features["transaction_day"] = (
        day.astype("int16")
    )

    # Feature 2: Transaction hour

    features["transaction_hour"] = (
        hour.astype("int8")
    )

    # Feature 3: Hour sine

    features["hour_sin"] = (
        np.sin(angle).astype("float32")
    )

    # Feature 4: Hour cosine

    features["hour_cos"] = (
        np.cos(angle).astype("float32")
    )

    # Feature 5: Night (00:00 - 05:59)

    features["is_night"] = (
        (hour >= 0) & (hour < 6)
    ).astype("int8")

    # Feature 6: Morning (06:00 - 11:59)

    features["is_morning"] = (
        (hour >= 6) & (hour < 12)
    ).astype("int8")

    # Feature 7: Afternoon (12:00 - 17:59)

    features["is_afternoon"] = (
        (hour >= 12) & (hour < 18)
    ).astype("int8")

    # Feature 8: Evening (18:00 - 23:59)

    features["is_evening"] = (
        (hour >= 18) & (hour < 24)
    ).astype("int8")

    logger.info(
        "Created %s time features for %s transactions.",
        features.shape[1],
        f"{len(features):,}"
    )

    return features

def create_historical_count_features(
    df: pd.DataFrame,
    account_column: str
) -> pd.DataFrame:
    """
    Generate historical account transaction counts
    using strictly earlier transaction steps.

    Transactions within the same step do not
    contribute to each other's history.
    """

    if account_column not in ["nameOrig", "nameDest"]:
        raise ValueError(
            "Unsupported account column."
        )

    required_columns = [
        account_column,
        "step"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df[required_columns].isna().any().any():
        raise ValueError(
            "Historical feature keys contain missing values."
        )

    if not pd.api.types.is_integer_dtype(df["step"]):
        raise TypeError("Transaction step must be an integer.")

    if (df["step"] < 1).any():
        raise ValueError("Transaction step must be positive.")

    prefix = (
        "sender"
        if account_column == "nameOrig"
        else "receiver"
    )

    logger.info(
        "Creating historical %s count features.",
        prefix
    )

    # Aggregate transactions by account and hour

    hourly_activity = (

        df.groupby(
            [account_column, "step"],
            sort=True,
            observed=True
        )

        .size()

        .rename("hourly_count")

        .reset_index()

    )

    # Calculate cumulative transaction counts

    cumulative_count = (

        hourly_activity.groupby(
            account_column,
            sort=False,
            observed=True
        )["hourly_count"]

        .cumsum()

    )

    # Exclude transactions from the current hour

    hourly_activity["previous_count"] = (

        cumulative_count

        - hourly_activity["hourly_count"]

    )

    # Merge historical counts with original rows

    merged = df[required_columns].merge(

        hourly_activity[
            required_columns + ["previous_count"]
        ],

        on=required_columns,

        how="left",

        sort=False,

        validate="many_to_one"

    )

    if len(merged) != len(df):
        raise ValueError(
            "Historical merge changed the row count."
        )

    if merged["previous_count"].isna().any():
        raise ValueError(
            "Historical count contains missing values."
        )

    if (
        merged["previous_count"] > np.iinfo(np.int32).max
    ).any():
        raise ValueError(
            "Historical count exceeds int32 range."
        )

    features = pd.DataFrame(index=df.index)

    features[f"{prefix}_previous_txn_count"] = (

        merged["previous_count"]
        .to_numpy(dtype=np.int32)

    )

    features[f"is_new_{prefix}"] = (

        features[f"{prefix}_previous_txn_count"] == 0

    ).astype("int8")

    logger.info(
        "Created %s historical %s features.",
        features.shape[1],
        prefix
    )

    return features

def create_historical_amount_features(
    df: pd.DataFrame,
    account_column: str
) -> pd.DataFrame:
    """
    Generate historical transaction amount features
    using strictly earlier transaction steps.

    Current-hour transactions are excluded from
    historical totals and averages.
    """

    if account_column not in ["nameOrig", "nameDest"]:
        raise ValueError(
            "Unsupported account column."
        )

    required_columns = [
        account_column,
        "step",
        "amount"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df[required_columns].isna().any().any():
        raise ValueError(
            "Historical inputs contain missing values."
        )

    if not pd.api.types.is_integer_dtype(df["step"]):
        raise TypeError(
            "Transaction step must be an integer."
        )

    if (df["step"] < 1).any():
        raise ValueError(
            "Transaction step must be positive."
        )

    if not pd.api.types.is_numeric_dtype(df["amount"]):
        raise TypeError(
            "Transaction amount must be numeric."
        )

    amount = df["amount"].to_numpy(
        dtype=np.float64
    )

    if not np.isfinite(amount).all():
        raise ValueError(
            "Transaction amount must be finite."
        )

    if (amount < 0).any():
        raise ValueError(
            "Transaction amount cannot be negative."
        )

    prefix = (
        "sender"
        if account_column == "nameOrig"
        else "receiver"
    )

    logger.info(
        "Creating historical %s amount features.",
        prefix
    )

    # Step 1: Aggregate account-hour activity

    hourly_activity = (

        df.groupby(
            [account_column, "step"],
            sort=True,
            observed=True
        )

        .agg(
            hourly_count=("amount", "size"),
            hourly_amount=("amount", "sum")
        )

        .reset_index()

    )

    # Step 2: Group hourly activity by account

    grouped = hourly_activity.groupby(
        account_column,
        sort=False,
        observed=True
    )

    # Step 3: Calculate cumulative counts and amounts

    hourly_activity["cumulative_count"] = (
        grouped["hourly_count"].cumsum()
    )

    hourly_activity["cumulative_amount"] = (
        grouped["hourly_amount"].cumsum()
    )

    # Step 4: Retrieve cumulative values
    # from the previous observed hour

    hourly_activity["previous_count"] = (

        grouped["cumulative_count"]
        .shift(1, fill_value=0)

    )

    hourly_activity["previous_total_amount"] = (

        grouped["cumulative_amount"]
        .shift(1, fill_value=0)

    )

    # Step 5: Calculate historical average

    previous_count = hourly_activity[
        "previous_count"
    ].to_numpy()

    previous_total = hourly_activity[
        "previous_total_amount"
    ].to_numpy(dtype=np.float64)

    hourly_activity["previous_avg_amount"] = (

        np.divide(
            previous_total,
            previous_count,
            out=np.full(
                len(hourly_activity),
                np.nan
            ),
            where=previous_count > 0
        )

    )

    # Step 6: Merge with original transaction rows

    merge_keys = [
        account_column,
        "step"
    ]

    merged = df[merge_keys].merge(

        hourly_activity[
            merge_keys + [
                "previous_total_amount",
                "previous_avg_amount"
            ]
        ],

        on=merge_keys,

        how="left",

        sort=False,

        validate="many_to_one"

    )

    if len(merged) != len(df):
        raise ValueError(
            "Historical merge changed the row count."
        )

    if merged["previous_total_amount"].isna().any():
        raise ValueError(
            "Historical total amount contains missing values."
        )

    # Step 7: Create output features

    features = pd.DataFrame(index=df.index)

    historical_average = merged[
        "previous_avg_amount"
    ].to_numpy(dtype=np.float64)

    features[f"{prefix}_previous_total_amount"] = (

        merged["previous_total_amount"]
        .to_numpy(dtype=np.float64)

    )

    features[f"{prefix}_previous_avg_amount"] = (
        historical_average
    )

    # Step 8: Amount-to-history ratio

    features[f"{prefix}_amount_to_history_ratio"] = (

        np.divide(
            amount,
            historical_average,
            out=np.full(len(df), np.nan),
            where=historical_average > 0
        )

    )

    # Step 9: Amount deviation

    features[f"{prefix}_amount_deviation"] = (
        amount - historical_average
    )

    logger.info(
        "Created %s historical %s amount features.",
        features.shape[1],
        prefix
    )

    return features

def create_rolling_velocity_features(
    df: pd.DataFrame,
    account_column: str
) -> pd.DataFrame:
    """
    Generate rolling 1-hour and 24-hour transaction
    features using strictly earlier transaction steps.
    """

    if account_column not in ["nameOrig", "nameDest"]:
        raise ValueError("Unsupported account column.")

    required_columns = [
        account_column,
        "step",
        "amount"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df[required_columns].isna().any().any():
        raise ValueError(
            "Rolling feature inputs contain missing values."
        )

    if not pd.api.types.is_integer_dtype(df["step"]):
        raise TypeError("Transaction step must be an integer.")

    if (df["step"] < 1).any():
        raise ValueError("Transaction step must be positive.")

    if not pd.api.types.is_numeric_dtype(df["amount"]):
        raise TypeError("Transaction amount must be numeric.")

    amount = df["amount"].to_numpy(dtype=np.float64)

    if not np.isfinite(amount).all():
        raise ValueError("Transaction amount must be finite.")

    if (amount < 0).any():
        raise ValueError("Transaction amount cannot be negative.")

    prefix = (
        "sender"
        if account_column == "nameOrig"
        else "receiver"
    )

    logger.info(
        "Creating rolling %s velocity features.",
        prefix
    )

    # Step 1: Convert account identifiers into integer codes

    account_codes, unique_accounts = pd.factorize(
        df[account_column],
        sort=False
    )

    steps = df["step"].to_numpy(dtype=np.int64)

    # Step 2: Create an internal account-hour table

    activity = pd.DataFrame({

        "account_code": account_codes,

        "step": steps,

        "amount": amount

    })

    # Step 3: Aggregate by account and hour

    hourly = (

        activity.groupby(
            ["account_code", "step"],
            sort=True
        )

        .agg(
            hourly_count=("amount", "size"),
            hourly_amount=("amount", "sum")
        )

        .reset_index()

    )

    del activity

    # Step 4: Create cumulative historical statistics

    grouped = hourly.groupby(
        "account_code",
        sort=False
    )

    hourly["cumulative_count"] = (
        grouped["hourly_count"].cumsum()
    )

    hourly["cumulative_amount"] = (
        grouped["hourly_amount"].cumsum()
    )

    hourly["previous_count"] = (
        grouped["cumulative_count"]
        .shift(1, fill_value=0)
    )

    hourly["previous_amount"] = (
        grouped["cumulative_amount"]
        .shift(1, fill_value=0)
    )

    # Step 5: Create sorted composite search keys

    stride = int(steps.max()) + 1

    max_key = (
        (len(unique_accounts) - 1) * stride
        + int(steps.max())
    )

    if max_key > np.iinfo(np.int64).max:
        raise ValueError("Composite key exceeds int64 range.")

    hourly_codes = hourly[
        "account_code"
    ].to_numpy(dtype=np.int64)

    hourly_steps = hourly[
        "step"
    ].to_numpy(dtype=np.int64)

    search_keys = (
        hourly_codes * stride + hourly_steps
    )

    # Map original transactions to account-hour groups

    transaction_keys = (
        account_codes.astype(np.int64) * stride
        + steps
    )

    row_positions = np.searchsorted(
        search_keys,
        transaction_keys,
        side="left"
    )

    if (row_positions >= len(search_keys)).any():
        raise ValueError("Invalid account-hour mapping.")

    if not np.array_equal(
        search_keys[row_positions],
        transaction_keys
    ):
        raise ValueError("Account-hour mapping failed.")

    previous_count = hourly[
        "previous_count"
    ].to_numpy(dtype=np.int64)

    previous_amount = hourly[
        "previous_amount"
    ].to_numpy(dtype=np.float64)

    features = pd.DataFrame(index=df.index)

    # Step 6: Calculate each rolling window

    for window in [1, 24]:

        lower_steps = np.maximum(
            hourly_steps - window,
            1
        )

        lower_keys = (
            hourly_codes * stride + lower_steps
        )

        lower_positions = np.searchsorted(
            search_keys,
            lower_keys,
            side="left"
        )

        window_count = (
            previous_count
            - previous_count[lower_positions]
        )

        window_amount = (
            previous_amount
            - previous_amount[lower_positions]
        )

        if (window_count < 0).any():
            raise ValueError("Negative rolling count.")

        if (window_count > np.iinfo(np.int32).max).any():
            raise ValueError("Rolling count exceeds int32 range.")

        # Map hourly results back to original rows

        counts = window_count[row_positions]

        totals = window_amount[row_positions]

        averages = np.divide(

            totals,

            counts,

            out=np.full(len(df), np.nan),

            where=counts > 0

        )

        features[f"{prefix}_txn_count_{window}h"] = (
            counts.astype("int32")
        )

        features[f"{prefix}_total_amount_{window}h"] = (
            totals
        )

        features[f"{prefix}_avg_amount_{window}h"] = (
            averages
        )

    logger.info(
        "Created %s rolling %s features.",
        features.shape[1],
        prefix
    )

    return features

def create_recency_features(
    df: pd.DataFrame,
    account_column: str
) -> pd.DataFrame:
    """
    Generate transaction recency and observed account
    age using distinct transaction steps.
    """

    if account_column not in ["nameOrig", "nameDest"]:
        raise ValueError("Unsupported account column.")

    required_columns = [account_column, "step"]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df[required_columns].isna().any().any():
        raise ValueError(
            "Recency inputs contain missing values."
        )

    if not pd.api.types.is_integer_dtype(df["step"]):
        raise TypeError("Transaction step must be an integer.")

    if (df["step"] < 1).any():
        raise ValueError("Transaction step must be positive.")

    prefix = (
        "sender"
        if account_column == "nameOrig"
        else "receiver"
    )

    logger.info(
        "Creating %s recency features.",
        prefix
    )

    # Step 1: Get unique account-hour combinations

    hourly = (

        df[required_columns]

        .drop_duplicates()

        .sort_values(required_columns)

        .reset_index(drop=True)

    )

    # Step 2: Group by account

    grouped = hourly.groupby(
        account_column,
        sort=False,
        observed=True
    )

    # Step 3: Calculate previous and first steps

    hourly["previous_step"] = (
        grouped["step"].shift(1)
    )

    hourly["first_step"] = (
        grouped["step"].transform("min")
    )

    # Step 4: Calculate recency and observed age

    hourly["hours_since_last_txn"] = (

        hourly["step"].astype("float64")

        - hourly["previous_step"]

    )

    hourly["observed_age_hours"] = (

        hourly["step"].astype("int64")

        - hourly["first_step"].astype("int64")

    )

    # Step 5: Map results to original transactions

    merged = df[required_columns].merge(

        hourly[
            required_columns + [
                "hours_since_last_txn",
                "observed_age_hours"
            ]
        ],

        on=required_columns,

        how="left",

        sort=False,

        validate="many_to_one"

    )

    if len(merged) != len(df):
        raise ValueError(
            "Recency merge changed the row count."
        )

    if merged["observed_age_hours"].isna().any():
        raise ValueError("Observed age mapping failed.")

    # Step 6: Construct feature DataFrame

    features = pd.DataFrame(index=df.index)

    features[f"{prefix}_hours_since_last_txn"] = (

        merged["hours_since_last_txn"]
        .to_numpy(dtype=np.float64)

    )

    features[f"{prefix}_observed_age_hours"] = (

        merged["observed_age_hours"]
        .to_numpy(dtype=np.int64)

    )

    logger.info(
        "Created %s %s recency features.",
        features.shape[1],
        prefix
    )

    return features

def create_activity_concentration_features(
    history: pd.DataFrame,
    prefix: str = "receiver"
) -> pd.DataFrame:
    """
    Calculate the fraction of previous transactions
    occurring within recent historical windows.
    """

    if prefix not in ["sender", "receiver"]:
        raise ValueError("Unsupported account prefix.")

    required_columns = [

        f"{prefix}_previous_txn_count",

        f"{prefix}_txn_count_1h",

        f"{prefix}_txn_count_24h"

    ]

    missing_columns = [
        col for col in required_columns
        if col not in history.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    lifetime = history[
        required_columns[0]
    ].to_numpy(dtype=np.float64)

    count_1h = history[
        required_columns[1]
    ].to_numpy(dtype=np.float64)

    count_24h = history[
        required_columns[2]
    ].to_numpy(dtype=np.float64)

    counts = np.column_stack(
        [lifetime, count_1h, count_24h]
    )

    if not np.isfinite(counts).all():
        raise ValueError("Invalid historical counts.")

    if (counts < 0).any():
        raise ValueError("Negative historical counts.")

    if not np.equal(counts, np.floor(counts)).all():
        raise ValueError("Counts must be integers.")

    if (count_1h > count_24h).any():
        raise ValueError("Invalid rolling count order.")

    if (count_24h > lifetime).any():
        raise ValueError("Rolling count exceeds lifetime count.")

    features = pd.DataFrame(index=history.index)

    for window, recent_count in [
        (1, count_1h),
        (24, count_24h)
    ]:

        features[
            f"{prefix}_activity_concentration_{window}h"
        ] = np.divide(

            recent_count,

            lifetime,

            out=np.full(len(history), np.nan),

            where=lifetime > 0

        )

    return features

def create_receiver_history_features(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Generate 16 historical receiver features using
    shared account-hour aggregation.

    Only transactions from strictly earlier steps
    contribute to historical statistics.
    """

    logger.info(
        "Creating consolidated receiver history features."
    )

    # 1. Input validation

    required = ["nameDest", "step", "amount"]

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df.empty:
        raise ValueError("Dataset is empty.")

    if df[required].isna().any().any():
        raise ValueError("Historical inputs contain missing values.")

    if not pd.api.types.is_integer_dtype(df["step"]):
        raise TypeError("Transaction step must be an integer.")

    if not df["nameDest"].str.fullmatch(r"[CM]\d+").all():
        raise ValueError("Invalid receiver account.")

    steps = df["step"].to_numpy(dtype=np.int64)
    amounts = df["amount"].to_numpy(dtype=np.float64)

    if (steps < 1).any():
        raise ValueError("Transaction step must be positive.")

    if steps.max() > np.iinfo(np.int16).max:
        raise ValueError("Transaction step exceeds supported range.")

    if len(df) > np.iinfo(np.int32).max:
        raise ValueError("Dataset exceeds supported count range.")

    if not np.isfinite(amounts).all():
        raise ValueError("Invalid transaction amounts.")

    if (amounts < 0).any():
        raise ValueError("Negative transaction amounts.")

    # 2. Encode receiver identifiers

    account_codes, _ = pd.factorize(
        df["nameDest"],
        sort=False
    )

    # 3. Create unique account-hour keys

    stride = int(steps.max()) + 1

    keys = (
        account_codes.astype(np.int64) * stride
        + steps
    )

    unique_keys, inverse, hourly_counts = np.unique(
        keys,
        return_inverse=True,
        return_counts=True
    )

    # 4. Aggregate transaction amounts

    hourly_amounts = np.bincount(
        inverse,
        weights=amounts,
        minlength=len(unique_keys)
    )

    hourly_accounts = unique_keys // stride
    hourly_steps = unique_keys % stride

    hourly = pd.DataFrame({
        "account": hourly_accounts,
        "step": hourly_steps,
        "count": hourly_counts,
        "amount": hourly_amounts
    })

    # 5. Calculate cumulative history

    grouped = hourly.groupby(
        "account",
        sort=False
    )

    cumulative_count = grouped["count"].cumsum()

    cumulative_amount = grouped["amount"].cumsum()

    previous_count = (
        cumulative_count - hourly["count"]
    ).to_numpy(dtype=np.int64)

    previous_amount = (

    cumulative_amount

    .groupby(hourly["account"], sort=False)

    .shift(1, fill_value=0.0)

    .to_numpy(dtype=np.float64)

)

    # 6. Historical averages

    previous_avg = np.divide(
        previous_amount,
        previous_count,
        out=np.full(len(hourly), np.nan),
        where=previous_count > 0
    )

    # 7. Recency and observed age

    previous_step = grouped["step"].shift(1)

    first_step = grouped["step"].transform("min")

    recency = (
        hourly["step"] - previous_step
    ).to_numpy(dtype=np.float32)

    observed_age = (
        hourly["step"] - first_step
    ).to_numpy(dtype=np.int16)

    # 8. Create output DataFrame

    features = pd.DataFrame(index=df.index)

    lifetime_count = previous_count[inverse]

    historical_avg = previous_avg[inverse]

    features["receiver_previous_txn_count"] = (
        lifetime_count.astype("int32")
    )

    features["is_new_receiver"] = (
        lifetime_count == 0
    ).astype("int8")

    features["receiver_previous_total_amount"] = (
        previous_amount[inverse]
    )

    features["receiver_previous_avg_amount"] = (
        historical_avg
    )

    features["receiver_amount_to_history_ratio"] = (
        np.divide(
            amounts,
            historical_avg,
            out=np.full(len(df), np.nan),
            where=historical_avg > 0
        )
    )

    features["receiver_amount_deviation"] = (
        amounts - historical_avg
    )

    # 9. Calculate rolling historical windows

    concentrations = {}

    for window in [1, 24]:

        lower_step = np.maximum(
            hourly_steps - window,
            1
        )

        lower_keys = (
            hourly_accounts * stride
            + lower_step
        )

        left_positions = np.searchsorted(
            unique_keys,
            lower_keys,
            side="left"
        )

        rolling_count = (
            previous_count
            - previous_count[left_positions]
        )

        rolling_amount = (
            previous_amount
            - previous_amount[left_positions]
        )

        # Remove insignificant floating-point errors
        rolling_amount = np.maximum(
            rolling_amount,
            0.0
        )

        rolling_amount[rolling_count == 0] = 0.0

        rolling_avg = np.divide(
            rolling_amount,
            rolling_count,
            out=np.full(len(hourly), np.nan),
            where=rolling_count > 0
        )

        features[f"receiver_txn_count_{window}h"] = (
            rolling_count[inverse].astype("int32")
        )

        features[f"receiver_total_amount_{window}h"] = (
            rolling_amount[inverse]
        )

        features[f"receiver_avg_amount_{window}h"] = (
            rolling_avg[inverse]
        )

        concentrations[window] = np.divide(
            rolling_count,
            previous_count,
            out=np.full(len(hourly), np.nan),
            where=previous_count > 0
        ).astype("float32")

    # 10. Add recency and concentration features

    features["receiver_hours_since_last_txn"] = (
        recency[inverse]
    )

    features["receiver_observed_age_hours"] = (
        observed_age[inverse]
    )

    for window in [1, 24]:

        features[
            f"receiver_activity_concentration_{window}h"
        ] = concentrations[window][inverse]

    logger.info(
        "Created %s historical features for %s transactions.",
        features.shape[1],
        f"{len(features):,}"
    )

    return features

def create_all_features(
    df: pd.DataFrame
) -> pd.DataFrame:
    """
    Generate all 40 engineered features.

    Feature groups:
        Financial: 9
        Account: 7
        Time: 8
        Historical receiver: 16

    Preserve the original transaction index.
    """

    logger.info(
        "Starting unified feature engineering."
    )

    if df.empty:
        raise ValueError("Dataset is empty.")

    if not df.index.is_unique:
        raise ValueError("Transaction index must be unique.")

    # Generate individual feature groups

    financial = create_financial_features(df)

    account = create_account_features(df)

    time_features = create_time_features(df)

    historical = create_receiver_history_features(df)

    feature_groups = {
        "financial": financial,
        "account": account,
        "time": time_features,
        "historical": historical
    }

    # Validate alignment before combining

    for group_name, group in feature_groups.items():

        if not group.index.equals(df.index):

            raise ValueError(
                f"Index mismatch in {group_name} features."
            )

        if len(group) != len(df):

            raise ValueError(
                f"Row count mismatch in {group_name} features."
            )

        logger.info(
            "%s features generated: %s",
            group_name,
            group.shape[1]
        )

    # Combine feature groups

    features = pd.concat(
        list(feature_groups.values()),
        axis=1
    )

    if not features.columns.is_unique:
        raise ValueError("Duplicate feature names detected.")

    if features.shape[1] != 40:
        raise ValueError(
            f"Expected 40 features, got {features.shape[1]}."
        )

    # Validate infinite values

    for column in features.columns:

        if np.isinf(
            features[column].to_numpy()
        ).any():

            raise ValueError(
                f"Infinite values detected in {column}."
            )

    logger.info(
        "Unified feature generation completed. Shape: %s",
        features.shape
    )

    return features