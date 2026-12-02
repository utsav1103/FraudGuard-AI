import pandas as pd
from configs.settings import APPROVED_MODEL_FEATURES
from configs.settings import (
    RAW_BASELINE_FEATURES,
    STRUCTURAL_EXCLUSIONS,
    SENDER_BALANCE_FEATURES,
    EXCLUDED_MODEL_COLUMNS
)


def get_model_feature_sets(
    engineered_columns
) -> dict[str, list[str]]:
    """
    Define candidate predictor sets for model experiments.

    No statistical fitting is performed here.
    """

    engineered_columns = list(engineered_columns)

    if len(engineered_columns) != len(
        set(engineered_columns)
    ):
        raise ValueError(
            "Duplicate engineered feature names."
        )

    prohibited = (
        set(engineered_columns)
        & set(EXCLUDED_MODEL_COLUMNS)
    )

    if prohibited:
        raise ValueError(
            f"Prohibited features: {prohibited}"
        )

    baseline = RAW_BASELINE_FEATURES.copy()

    enhanced = baseline + [
        column
        for column in engineered_columns
        if column not in STRUCTURAL_EXCLUSIONS
    ]

    ablation = [
        column
        for column in enhanced
        if column not in SENDER_BALANCE_FEATURES
    ]

    feature_sets = {
        "baseline": baseline,
        "enhanced": enhanced,
        "ablation": ablation
    }

    for name, columns in feature_sets.items():

        if len(columns) != len(set(columns)):

            raise ValueError(
                f"Duplicate predictors in {name}."
            )
    for columns in [baseline, enhanced, ablation]:
        validate_predictor_columns(columns)

    return feature_sets

import numpy as np

from sklearn.preprocessing import OneHotEncoder

from configs.settings import TRANSACTION_TYPES


def create_categorical_encoder(
    sparse_output: bool = True
) -> OneHotEncoder:
    """
    Create an unfitted one-hot encoder for
    PaySim transaction types.

    Categories are defined by the project schema.
    Unknown categories are encoded as all zeros.
    """

    return OneHotEncoder(
        categories=[TRANSACTION_TYPES],
        handle_unknown="ignore",
        sparse_output=sparse_output,
        dtype=np.float32,
        drop=None
    )

from configs.settings import (
    CATEGORICAL_FEATURES,
    BINARY_FEATURES,
    CYCLICAL_FEATURES,
    BOUNDED_RATIO_FEATURES
)


def get_preprocessing_groups(
    feature_columns
) -> dict[str, list[str]]:
    """
    Classify model predictors into
    preprocessing groups.
    """

    feature_columns = list(feature_columns)

    if len(feature_columns) != len(
        set(feature_columns)
    ):
        raise ValueError(
            "Duplicate feature names."
        )

    categorical = [
        col for col in feature_columns
        if col in CATEGORICAL_FEATURES
    ]

    binary = [
        col for col in feature_columns
        if col in BINARY_FEATURES
    ]

    cyclical = [
        col for col in feature_columns
        if col in CYCLICAL_FEATURES
    ]

    bounded = [
        col for col in feature_columns
        if col in BOUNDED_RATIO_FEATURES
    ]

    assigned = set(
        categorical
        + binary
        + cyclical
        + bounded
    )

    continuous = [
        col for col in feature_columns
        if col not in assigned
    ]

    return {
        "categorical": categorical,
        "binary": binary,
        "cyclical": cyclical,
        "bounded": bounded,
        "continuous": continuous
    }

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import (
    StandardScaler,
    RobustScaler
)

from sklearn.pipeline import Pipeline


def create_numerical_transformer(
    model_type: str = "logistic",
    scaler_type: str = "standard"
):
    """
    Create an unfitted continuous numerical
    transformer for the selected model.
    """

    supported_models = {
        "logistic",
        "random_forest",
        "xgboost"
    }

    if model_type not in supported_models:

        raise ValueError(
            f"Unsupported model: {model_type}"
        )

    if scaler_type not in {
        "standard",
        "robust"
    }:

        raise ValueError(
            f"Unsupported scaler: {scaler_type}"
        )

    if model_type == "xgboost":

        return "passthrough"

    steps = [
        (
            "imputer",
            SimpleImputer(
                strategy="median",
                keep_empty_features=True
            )
        )
    ]

    if model_type == "logistic":

        scaler = (
            StandardScaler()
            if scaler_type == "standard"
            else RobustScaler()
        )

        steps.append(
            ("scaler", scaler)
        )

    return Pipeline(steps)

from sklearn.impute import MissingIndicator


def create_missing_indicator():

    """
    Generate one missing-value indicator
    for every supplied numerical feature.
    """

    return MissingIndicator(
        features="all",
        sparse=False
    )

def create_bounded_transformer(
    model_type: str = "logistic"
):
    """
    Preserve bounded feature ranges.

    Replace missing ratios with zero for
    models requiring imputation.
    """

    if model_type == "xgboost":

        return "passthrough"

    if model_type not in {
        "logistic",
        "random_forest"
    }:

        raise ValueError(
            f"Unsupported model: {model_type}"
        )

    return SimpleImputer(
        strategy="constant",
        fill_value=0.0,
        keep_empty_features=True
    )

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import FunctionTransformer

from configs.settings import (
    MISSING_INDICATOR_FEATURES,
    EXCLUDED_MODEL_COLUMNS
)


def create_preprocessor(
    feature_columns,
    model_type: str = "logistic",
    scaler_type: str = "standard"
):
    """
    Create an unfitted, model-specific
    preprocessing pipeline.
    """

    feature_columns = validate_predictor_columns(
    feature_columns
)

    if not feature_columns:
        raise ValueError("No predictors supplied.")

    supported_models = {
        "logistic",
        "random_forest",
        "xgboost"
    }

    if model_type not in supported_models:
        raise ValueError(
            f"Unsupported model: {model_type}"
        )

    prohibited = set(
        EXCLUDED_MODEL_COLUMNS
    ) | {
        "step",
        "transaction_day"
    }

    invalid_features = (
        set(feature_columns) & prohibited
    )

    if invalid_features:
        raise ValueError(
            f"Prohibited predictors: {invalid_features}"
        )

    groups = get_preprocessing_groups(
        feature_columns
    )

    transformers = []

    if groups["categorical"]:

        transformers.append((
            "categorical",
            create_categorical_encoder(
                sparse_output=False
            ),
            groups["categorical"]
        ))

    if groups["continuous"]:

        transformers.append((
            "continuous",
            create_numerical_transformer(
                model_type=model_type,
                scaler_type=scaler_type
            ),
            groups["continuous"]
        ))

    if groups["binary"]:

        transformers.append((
            "binary",
            "passthrough",
            groups["binary"]
        ))

    if groups["cyclical"]:

        transformers.append((
            "cyclical",
            "passthrough",
            groups["cyclical"]
        ))

    if groups["bounded"]:

        transformers.append((
            "bounded",
            create_bounded_transformer(
                model_type=model_type
            ),
            groups["bounded"]
        ))

    if model_type != "xgboost":

        indicator_columns = [
            col for col in feature_columns
            if col in MISSING_INDICATOR_FEATURES
        ]

        if indicator_columns:

            transformers.append((
                "missing",
                create_missing_indicator(),
                indicator_columns
            ))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
        verbose_feature_names_out=True
    )

def convert_to_float32(X):
    """
    Convert numerical features to float32 safely.

    Preserve NaN values for models supporting
    native missing-value handling.
    """

    with np.errstate(over="ignore", invalid="ignore"):
        result = np.asarray(X, dtype=np.float32)

    if np.isinf(result).any():
        raise ValueError(
            "Infinite values or float32 overflow detected."
        )

    return result

from sklearn import set_config

set_config(display="text")

def create_preprocessing_pipeline(
    feature_columns,
    model_type: str = "logistic",
    scaler_type: str = "standard"
):
    """
    Build the complete unfitted
    preprocessing pipeline.
    """

    preprocessor = create_preprocessor(
        feature_columns=feature_columns,
        model_type=model_type,
        scaler_type=scaler_type
    )

    return Pipeline([
        (
            "preprocessor",
            preprocessor
        ),
        (
            "float32",
            FunctionTransformer(
                convert_to_float32,
                feature_names_out="one-to-one"
            )
        )
    ])

def validate_predictor_columns(feature_columns):
    """
    Reject empty, duplicate or unapproved predictors.
    """

    if isinstance(feature_columns, str):
        raise ValueError(
            "Predictors must be a collection of column names."
        )

    columns = list(feature_columns)

    if not columns:
        raise ValueError(
            "Predictor list cannot be empty."
        )

    if not all(isinstance(col, str) for col in columns):
        raise ValueError(
            "Predictor names must be strings."
        )

    if len(columns) != len(set(columns)):
        raise ValueError(
            "Duplicate predictors detected."
        )

    unapproved = sorted(
        set(columns) - set(APPROVED_MODEL_FEATURES)
    )

    if unapproved:
        raise ValueError(
            f"Unapproved predictors: {unapproved}"
        )

    return columns