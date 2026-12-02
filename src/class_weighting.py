import numpy as np
import pandas as pd

from sklearn.utils.class_weight import (
    compute_class_weight,
    compute_sample_weight
)
def validate_binary_target(y) -> np.ndarray:
    """
    Validate binary classification labels.
    """

    labels = np.asarray(y)

    if labels.ndim != 1:
        raise ValueError(
            "Target must be one-dimensional."
        )

    if labels.size == 0:
        raise ValueError(
            "Target cannot be empty."
        )

    if pd.isna(labels).any():
        raise ValueError(
            "Target contains missing values."
        )

    if not np.isin(labels, [0, 1]).all():
        raise ValueError(
            "Target must contain only 0 and 1."
        )

    if np.unique(labels).size != 2:
        raise ValueError(
            "Both target classes are required."
        )

    return labels.astype(np.int8, copy=False)

def calculate_class_weights(y) -> dict[int, float]:
    """
    Calculate balanced binary class weights.
    """

    labels = validate_binary_target(y)

    classes = np.array([0, 1])

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=labels
    )

    return {
        int(label): float(weight)
        for label, weight in zip(classes, weights)
    }

def generate_sample_weights(y) -> np.ndarray:
    """
    Generate balanced per-observation weights.
    """

    labels = validate_binary_target(y)

    return compute_sample_weight(
        class_weight="balanced",
        y=labels
    )

def calculate_scale_pos_weight(y) -> float:
    """
    Calculate negative-to-positive class ratio.
    """

    labels = validate_binary_target(y)

    counts = np.bincount(
        labels,
        minlength=2
    )

    return float(counts[0] / counts[1])

def summarize_class_imbalance(y) -> dict:
    """
    Generate binary class imbalance statistics.
    """

    labels = validate_binary_target(y)

    counts = np.bincount(
        labels,
        minlength=2
    )

    negative = int(counts[0])

    positive = int(counts[1])

    total = negative + positive

    return {
        "total_samples": total,

        "negative_count": negative,

        "positive_count": positive,

        "fraud_rate": positive / total,

        "fraud_percentage": positive / total * 100,

        "imbalance_ratio": negative / positive,

        "dummy_accuracy": negative / total,

        "class_weights": calculate_class_weights(labels),

        "scale_pos_weight": negative / positive
    }