import numpy as np
import pytest

from src.class_weighting import (
    validate_binary_target,
    calculate_class_weights,
    generate_sample_weights,
    calculate_scale_pos_weight,
    summarize_class_imbalance
)


@pytest.fixture
def imbalanced_labels():

    return np.array([
        0, 0, 0, 0,
        0, 0, 0, 0,
        1, 1
    ])

def test_valid_binary_target(imbalanced_labels):

    result = validate_binary_target(
        imbalanced_labels
    )

    assert result.dtype == np.int8


def test_class_weights(imbalanced_labels):

    result = calculate_class_weights(
        imbalanced_labels
    )

    assert result[0] == pytest.approx(0.625)
    assert result[1] == pytest.approx(2.5)


def test_balanced_classes():

    result = calculate_class_weights(
        [0, 0, 1, 1]
    )

    assert result == {0: 1.0, 1: 1.0}


def test_sample_weight_shape(imbalanced_labels):

    weights = generate_sample_weights(
        imbalanced_labels
    )

    assert weights.shape == (10,)


def test_sample_weight_mean(imbalanced_labels):

    weights = generate_sample_weights(
        imbalanced_labels
    )

    assert weights.mean() == pytest.approx(1.0)


def test_sample_weight_values(imbalanced_labels):

    weights = generate_sample_weights(
        imbalanced_labels
    )

    assert np.allclose(
        weights[imbalanced_labels == 0],
        0.625
    )

    assert np.allclose(
        weights[imbalanced_labels == 1],
        2.5
    )


def test_equal_aggregate_weight(imbalanced_labels):

    weights = generate_sample_weights(
        imbalanced_labels
    )

    negative_weight = weights[
        imbalanced_labels == 0
    ].sum()

    positive_weight = weights[
        imbalanced_labels == 1
    ].sum()

    assert negative_weight == pytest.approx(
        positive_weight
    )


def test_scale_pos_weight(imbalanced_labels):

    result = calculate_scale_pos_weight(
        imbalanced_labels
    )

    assert result == pytest.approx(4.0)


def test_imbalance_summary(imbalanced_labels):

    result = summarize_class_imbalance(
        imbalanced_labels
    )

    assert result["total_samples"] == 10
    assert result["negative_count"] == 8
    assert result["positive_count"] == 2
    assert result["fraud_rate"] == pytest.approx(0.2)
    assert result["imbalance_ratio"] == pytest.approx(4.0)


def test_input_not_modified(imbalanced_labels):

    original = imbalanced_labels.copy()

    generate_sample_weights(imbalanced_labels)

    np.testing.assert_array_equal(
        imbalanced_labels,
        original
    )

@pytest.mark.parametrize(
    "invalid_labels",
    [
        [],
        [0, 0, 0],
        [1, 1, 1],
        [0, 1, 2],
        [0, 1, -1],
        [0, 1, np.nan],
        [0, 1, np.inf],
        [0, 1, 0.5],
        [[0, 1], [1, 0]],
        ["legitimate", "fraud"]
    ]
)
def test_invalid_binary_targets(invalid_labels):

    with pytest.raises(ValueError):

        validate_binary_target(
            invalid_labels
        )

