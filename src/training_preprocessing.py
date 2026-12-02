import logging

import joblib
import numpy as np
import pandas as pd

from sklearn.utils.validation import check_is_fitted

from configs.settings import TARGET_COLUMN

from src.preprocessing import (
    create_preprocessing_pipeline,
    validate_predictor_columns
)

logger = logging.getLogger(__name__)

def validate_transformed_matrix(
    matrix,
    expected_rows: int,
    expected_columns: int,
    model_type: str
) -> None:
    """
    Validate transformed numerical predictors.
    """

    if model_type not in {
        "logistic",
        "random_forest",
        "xgboost"
    }:
        raise ValueError("Unsupported model type.")

    if not isinstance(matrix, np.ndarray):
        raise ValueError(
            "Expected a NumPy array."
        )

    if matrix.ndim != 2:
        raise ValueError(
            "Matrix must be two-dimensional."
        )

    if matrix.shape != (
        expected_rows,
        expected_columns
    ):
        raise ValueError(
            f"Unexpected matrix shape: {matrix.shape}"
        )

    if matrix.dtype != np.float32:
        raise ValueError(
            "Expected float32 predictors."
        )

    if np.isinf(matrix).any():
        raise ValueError(
            "Infinite values detected."
        )

    if model_type != "xgboost":

        if np.isnan(matrix).any():
            raise ValueError(
                "Unexpected missing values."
            )

def validate_preprocessing_input(
    X: pd.DataFrame,
    feature_columns
) -> None:
    """
    Validate predictor schema before preprocessing.
    """

    feature_columns = validate_predictor_columns(
        feature_columns
    )

    if not isinstance(X, pd.DataFrame):
        raise ValueError(
            "Expected a Pandas DataFrame."
        )

    if X.empty:
        raise ValueError(
            "Predictor dataset cannot be empty."
        )

    if TARGET_COLUMN in X.columns:
        raise ValueError(
            "Target leakage detected."
        )

    if X.columns.tolist() != feature_columns:
        raise ValueError(
            "Predictor schema or ordering mismatch."
        )

    if not X.index.is_unique:
        raise ValueError(
            "Duplicate predictor indices detected."
        )
def fit_training_preprocessor(
    X_train: pd.DataFrame,
    feature_columns,
    model_type: str,
    scaler_type: str = "standard"
):
    """
    Fit preprocessing exclusively on training data.
    """

    feature_columns = validate_predictor_columns(
        feature_columns
    )

    validate_preprocessing_input(
        X_train,
        feature_columns
    )

    pipeline = create_preprocessing_pipeline(
        feature_columns=feature_columns,
        model_type=model_type,
        scaler_type=scaler_type
    )

    X_processed = pipeline.fit_transform(
        X_train
    )

    feature_names = (
        pipeline.get_feature_names_out().tolist()
    )

    if len(feature_names) != len(set(feature_names)):
        raise ValueError(
            "Duplicate transformed feature names."
        )

    validate_transformed_matrix(
        X_processed,
        expected_rows=len(X_train),
        expected_columns=len(feature_names),
        model_type=model_type
    )

    logger.info(
        "Training preprocessing | Model: %s | Shape: %s",
        model_type,
        X_processed.shape
    )

    return pipeline, X_processed, feature_names

def transform_model_partition(
    pipeline,
    X: pd.DataFrame,
    model_type: str
) -> np.ndarray:
    """
    Transform observations using fitted preprocessing.
    """

    check_is_fitted(
    pipeline.named_steps["preprocessor"],
    attributes=["transformers_"]
)

    expected_features = (
        pipeline.feature_names_in_.tolist()
    )

    validate_preprocessing_input(
        X,
        expected_features
    )

    state_before = joblib.hash(pipeline)

    transformed = pipeline.transform(X)

    state_after = joblib.hash(pipeline)

    if state_before != state_after:
        raise RuntimeError(
            "Fitted preprocessing state was modified."
        )

    expected_columns = len(
        pipeline.get_feature_names_out()
    )

    validate_transformed_matrix(
        transformed,
        expected_rows=len(X),
        expected_columns=expected_columns,
        model_type=model_type
    )

    return transformed