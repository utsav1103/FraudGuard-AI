"""
Classification evaluation utilities for FraudGuard AI.
"""

import numpy as np
import pandas as pd

from sklearn.metrics import (
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
    auc
)

from configs.settings import (
    DEFAULT_CLASSIFICATION_THRESHOLD
)

def validate_evaluation_inputs(
    y_true,
    y_probability
):
    """
    Validate binary labels and fraud probabilities.
    """

    y_true = np.asarray(y_true)

    y_probability = np.asarray(
        y_probability,
        dtype=np.float64
    )

    if y_true.ndim != 1:
        raise ValueError(
            "Target labels must be one-dimensional."
        )

    if y_probability.ndim != 1:
        raise ValueError(
            "Probabilities must be one-dimensional."
        )

    if len(y_true) == 0:
        raise ValueError(
            "Evaluation inputs cannot be empty."
        )

    if len(y_true) != len(y_probability):
        raise ValueError(
            "Labels and probabilities must have equal length."
        )

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError(
            "Target labels must contain only 0 and 1."
        )

    if not np.isfinite(y_probability).all():
        raise ValueError(
            "Probabilities must be finite."
        )

    if (
        (y_probability < 0).any()
        or (y_probability > 1).any()
    ):
        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    return y_true.astype(np.int8), y_probability

def probabilities_to_predictions(
    y_probability,
    threshold=DEFAULT_CLASSIFICATION_THRESHOLD
):
    """
    Convert fraud probabilities into binary predictions.
    """

    if not np.isfinite(threshold):
        raise ValueError(
            "Threshold must be finite."
        )

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Threshold must be between 0 and 1."
        )

    probabilities = np.asarray(
        y_probability,
        dtype=np.float64
    )

    if probabilities.ndim != 1:
        raise ValueError(
            "Probabilities must be one-dimensional."
        )

    if probabilities.size == 0:
        raise ValueError(
            "Probabilities cannot be empty."
        )

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Probabilities must be finite."
        )

    if (
        (probabilities < 0).any()
        or (probabilities > 1).any()
    ):
        raise ValueError(
            "Probabilities must be between 0 and 1."
        )

    return (
        probabilities >= threshold
    ).astype(np.int8)

def calculate_confusion_metrics(
    y_true,
    y_pred
):
    """
    Calculate threshold-dependent classification metrics.
    """

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError(
            "Labels must be one-dimensional."
        )

    if len(y_true) == 0:
        raise ValueError(
            "Labels cannot be empty."
        )

    if len(y_true) != len(y_pred):
        raise ValueError(
            "Label lengths must match."
        )

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError(
            "Invalid target labels."
        )

    if not np.isin(y_pred, [0, 1]).all():
        raise ValueError(
            "Invalid predicted labels."
        )

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    ).ravel()

    specificity = (
        tn / (tn + fp)
        if tn + fp > 0
        else None
    )

    false_positive_rate = (
        fp / (fp + tn)
        if fp + tn > 0
        else None
    )

    false_negative_rate = (
        fn / (fn + tp)
        if fn + tp > 0
        else None
    )

    both_classes = (
        np.unique(y_true).size == 2
    )

    return {
        "total_samples": int(len(y_true)),

        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),

        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),

        "precision": float(
            precision_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_true,
                y_pred,
                zero_division=0
            )
        ),

        "specificity": (
            float(specificity)
            if specificity is not None
            else None
        ),

        "false_positive_rate": (
            float(false_positive_rate)
            if false_positive_rate is not None
            else None
        ),

        "false_negative_rate": (
            float(false_negative_rate)
            if false_negative_rate is not None
            else None
        ),

        "balanced_accuracy": (
            float(
                balanced_accuracy_score(
                    y_true,
                    y_pred
                )
            )
            if both_classes
            else None
        ),

        "mcc": (
            float(
                matthews_corrcoef(
                    y_true,
                    y_pred
                )
            )
            if both_classes
            else None
        )
    }

def calculate_ranking_metrics(
    y_true,
    y_probability
):
    """
    Calculate threshold-independent ranking metrics.
    """

    y_true, y_probability = (
        validate_evaluation_inputs(
            y_true,
            y_probability
        )
    )

    fraud_prevalence = float(
        y_true.mean()
    )

    # Ranking metrics are not considered meaningful
    # for our single-class monitoring windows.

    if np.unique(y_true).size < 2:

        return {
            "roc_auc": None,
            "average_precision": None,
            "pr_auc": None,
            "ks_statistic": None,
            "fraud_prevalence": fraud_prevalence,
            "ranking_metrics_available": False
        }

    fpr, tpr, _ = roc_curve(
        y_true,
        y_probability
    )

    precision, recall, _ = (
        precision_recall_curve(
            y_true,
            y_probability
        )
    )

    ks_statistic = np.max(
        tpr - fpr
    )

    return {
        "roc_auc": float(
            roc_auc_score(
                y_true,
                y_probability
            )
        ),

        "average_precision": float(
            average_precision_score(
                y_true,
                y_probability
            )
        ),

        "pr_auc": float(
            auc(recall, precision)
        ),

        "ks_statistic": float(
            ks_statistic
        ),

        "fraud_prevalence": fraud_prevalence,

        "ranking_metrics_available": True
    }

def evaluate_classifier(
    y_true,
    y_probability,
    threshold=DEFAULT_CLASSIFICATION_THRESHOLD
):
    """
    Perform complete binary classification evaluation.
    """

    y_true, y_probability = (
        validate_evaluation_inputs(
            y_true,
            y_probability
        )
    )

    y_pred = probabilities_to_predictions(
        y_probability,
        threshold=threshold
    )

    confusion_metrics = (
        calculate_confusion_metrics(
            y_true,
            y_pred
        )
    )

    ranking_metrics = (
        calculate_ranking_metrics(
            y_true,
            y_probability
        )
    )

    return {
        "threshold": float(threshold),
        **confusion_metrics,
        **ranking_metrics
    }
def generate_evaluation_curves(
    y_true,
    y_probability
):
    """
    Generate ROC and Precision-Recall curve data.
    """

    y_true, y_probability = (
        validate_evaluation_inputs(
            y_true,
            y_probability
        )
    )

    if np.unique(y_true).size < 2:
        raise ValueError(
            "Curve generation requires both classes."
        )

    fpr, tpr, roc_thresholds = roc_curve(
        y_true,
        y_probability
    )

    precision, recall, pr_thresholds = (
        precision_recall_curve(
            y_true,
            y_probability
        )
    )

    roc_df = pd.DataFrame({
        "False_Positive_Rate": fpr,
        "True_Positive_Rate": tpr,
        "Threshold": roc_thresholds
    })

    pr_df = pd.DataFrame({
        "Precision": precision,
        "Recall": recall,

        "Threshold": np.append(
            pr_thresholds,
            np.nan
        )
    })

    return {
        "roc_curve": roc_df,
        "pr_curve": pr_df
    }