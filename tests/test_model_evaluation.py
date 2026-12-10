import numpy as np
import pytest

from src.model_evaluation import (
    validate_evaluation_inputs,
    probabilities_to_predictions,
    calculate_confusion_metrics,
    calculate_ranking_metrics,
    evaluate_classifier,
    generate_evaluation_curves
)


@pytest.fixture
def sample_data():

    y_true = np.array([
        0, 0, 1, 1
    ])

    probabilities = np.array([
        0.1, 0.4, 0.6, 0.9
    ])

    return y_true, probabilities

def test_valid_inputs(sample_data):

    y, p = sample_data

    labels, probabilities = (
        validate_evaluation_inputs(y, p)
    )

    assert labels.dtype == np.int8

    assert len(probabilities) == 4


def test_empty_inputs():

    with pytest.raises(ValueError):

        validate_evaluation_inputs([], [])


def test_mismatched_lengths():

    with pytest.raises(ValueError):

        validate_evaluation_inputs(
            [0, 1],
            [0.5]
        )


def test_invalid_labels():

    with pytest.raises(ValueError):

        validate_evaluation_inputs(
            [0, 2],
            [0.1, 0.9]
        )


def test_invalid_dimensions():

    with pytest.raises(ValueError):

        validate_evaluation_inputs(
            [[0, 1]],
            [0.1, 0.9]
        )

@pytest.mark.parametrize(
    "invalid_probability",
    [
        -0.1,
        1.1,
        np.nan,
        np.inf,
        -np.inf
    ]
)
def test_invalid_probability(
    invalid_probability
):

    with pytest.raises(ValueError):

        validate_evaluation_inputs(
            [0, 1],
            [0.2, invalid_probability]
        )

def test_default_threshold():

    predictions = (
        probabilities_to_predictions(
            [0.1, 0.5, 0.9]
        )
    )

    np.testing.assert_array_equal(
        predictions,
        [0, 1, 1]
    )


def test_threshold_zero():

    predictions = (
        probabilities_to_predictions(
            [0.0, 0.5, 1.0],
            threshold=0
        )
    )

    np.testing.assert_array_equal(
        predictions,
        [1, 1, 1]
    )


def test_threshold_one():

    predictions = (
        probabilities_to_predictions(
            [0.0, 0.5, 1.0],
            threshold=1
        )
    )

    np.testing.assert_array_equal(
        predictions,
        [0, 0, 1]
    )


@pytest.mark.parametrize(
    "threshold",
    [-0.1, 1.1]
)
def test_invalid_threshold(threshold):

    with pytest.raises(ValueError):

        probabilities_to_predictions(
            [0.2, 0.8],
            threshold=threshold
        )
def test_perfect_predictions():

    metrics = calculate_confusion_metrics(
        [0, 0, 1, 1],
        [0, 0, 1, 1]
    )

    assert metrics["accuracy"] == 1.0

    assert metrics["f1_score"] == 1.0


def test_confusion_counts():

    metrics = calculate_confusion_metrics(
        [0, 0, 1, 1],
        [0, 1, 0, 1]
    )

    assert metrics["true_negative"] == 1
    assert metrics["false_positive"] == 1
    assert metrics["false_negative"] == 1
    assert metrics["true_positive"] == 1


def test_all_negative_predictions():

    metrics = calculate_confusion_metrics(
        [0, 0, 1, 1],
        [0, 0, 0, 0]
    )

    assert metrics["recall"] == 0

    assert metrics["specificity"] == 1

    assert metrics["f1_score"] == 0


def test_invalid_predicted_labels():

    with pytest.raises(ValueError):

        calculate_confusion_metrics(
            [0, 1],
            [0, 2]
        )


def test_single_class_confusion():

    metrics = calculate_confusion_metrics(
        [0, 0, 0],
        [0, 1, 0]
    )

    assert metrics["true_negative"] == 2

    assert metrics["false_positive"] == 1

    assert metrics["balanced_accuracy"] is None

def test_perfect_roc_auc(sample_data):

    y, p = sample_data

    metrics = calculate_ranking_metrics(
        y,
        p
    )

    assert metrics["roc_auc"] == 1.0


def test_perfect_average_precision(sample_data):

    y, p = sample_data

    metrics = calculate_ranking_metrics(
        y,
        p
    )

    assert metrics["average_precision"] == 1.0


def test_constant_probability_ranking():

    metrics = calculate_ranking_metrics(
        [0, 0, 0, 1],
        [0.5, 0.5, 0.5, 0.5]
    )

    assert metrics["roc_auc"] == 0.5

    assert metrics["average_precision"] == 0.25

    assert metrics["ks_statistic"] == 0


def test_perfect_ks(sample_data):

    y, p = sample_data

    metrics = calculate_ranking_metrics(
        y,
        p
    )

    assert metrics["ks_statistic"] == 1.0


def test_single_class_ranking():

    metrics = calculate_ranking_metrics(
        [0, 0, 0],
        [0.1, 0.2, 0.3]
    )

    assert metrics["roc_auc"] is None

    assert metrics["average_precision"] is None

    assert not metrics[
        "ranking_metrics_available"
    ]

def test_complete_evaluation(sample_data):

    y, p = sample_data

    metrics = evaluate_classifier(y, p)

    assert metrics["accuracy"] == 1.0

    assert metrics["roc_auc"] == 1.0

    assert metrics["threshold"] == 0.5


def test_threshold_independent_auc(sample_data):

    y, p = sample_data

    first = evaluate_classifier(
        y,
        p,
        threshold=0.2
    )

    second = evaluate_classifier(
        y,
        p,
        threshold=0.8
    )

    assert (
        first["roc_auc"]
        == second["roc_auc"]
    )

    assert (
        first["average_precision"]
        == second["average_precision"]
    )


def test_generate_roc_curve(sample_data):

    y, p = sample_data

    curves = generate_evaluation_curves(
        y,
        p
    )

    assert "roc_curve" in curves

    assert len(curves["roc_curve"]) > 0


def test_generate_pr_curve(sample_data):

    y, p = sample_data

    curves = generate_evaluation_curves(
        y,
        p
    )

    assert "pr_curve" in curves

    assert len(curves["pr_curve"]) > 0

    assert np.isnan(
        curves["pr_curve"][
            "Threshold"
        ].iloc[-1]
    )


def test_single_class_curve_rejected():

    with pytest.raises(ValueError):

        generate_evaluation_curves(
            [0, 0],
            [0.1, 0.2]
        )