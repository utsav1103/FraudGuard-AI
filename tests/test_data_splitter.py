import pandas as pd
import pytest

from src.data_splitter import (
    validate_split_input,
    validate_split_boundaries,
    create_split_masks,
    chronological_split,
    validate_split_integrity
)

@pytest.fixture
def sample_transactions():

    return pd.DataFrame({

        "step": [1, 1, 2, 2, 3, 3, 4, 4],

        "amount": [
            100, 200, 300, 400,
            500, 600, 700, 800
        ],

        "isFraud": [
            0, 1, 0, 1,
            0, 1, 0, 1
        ]
    })

def test_valid_split(sample_transactions):

    result = chronological_split(
        sample_transactions, 2, 3
    )

    assert len(result["train"]) == 4
    assert len(result["validation"]) == 2
    assert len(result["test"]) == 2


def test_split_boundaries(sample_transactions):

    result = chronological_split(
        sample_transactions, 2, 3
    )

    assert result["train"]["step"].max() == 2
    assert result["validation"]["step"].min() == 3
    assert result["test"]["step"].min() == 4


def test_complete_coverage(sample_transactions):

    result = chronological_split(
        sample_transactions, 2, 3
    )

    restored = pd.concat(result.values())

    pd.testing.assert_frame_equal(
        restored,
        sample_transactions
    )


def test_no_mask_overlap(sample_transactions):

    masks = create_split_masks(
        sample_transactions, 2, 3
    )

    assert not (
        masks["train"] & masks["validation"]
    ).any()

    assert not (
        masks["train"] & masks["test"]
    ).any()

    assert not (
        masks["validation"] & masks["test"]
    ).any()


def test_input_not_modified(sample_transactions):

    original = sample_transactions.copy(deep=True)

    chronological_split(
        sample_transactions, 2, 3
    )

    pd.testing.assert_frame_equal(
        sample_transactions,
        original
    )

def test_empty_dataset(sample_transactions):

    with pytest.raises(ValueError):

        chronological_split(
            sample_transactions.iloc[:0],
            2, 3
        )


def test_missing_time_column(sample_transactions):

    invalid = sample_transactions.drop(
        columns=["step"]
    )

    with pytest.raises(ValueError):

        chronological_split(invalid, 2, 3)


def test_missing_target_column(sample_transactions):

    invalid = sample_transactions.drop(
        columns=["isFraud"]
    )

    with pytest.raises(ValueError):

        chronological_split(invalid, 2, 3)


def test_unsorted_dataset(sample_transactions):

    invalid = sample_transactions.iloc[::-1]

    with pytest.raises(ValueError):

        chronological_split(invalid, 2, 3)


def test_invalid_target(sample_transactions):

    invalid = sample_transactions.copy()

    invalid.loc[0, "isFraud"] = 2

    with pytest.raises(ValueError):

        chronological_split(invalid, 2, 3)

@pytest.mark.parametrize(
    "train_end, validation_end",
    [
        (0, 3),
        (3, 2),
        (2, 2),
        (2, 4),
        (2.5, 3)
    ]
)
def test_invalid_boundaries(
    sample_transactions,
    train_end,
    validation_end
):

    with pytest.raises(ValueError):

        chronological_split(
            sample_transactions,
            train_end,
            validation_end
        )
def test_duplicate_index(sample_transactions):

    invalid = sample_transactions.copy()

    invalid.index = [0, 0, 1, 2, 3, 4, 5, 6]

    with pytest.raises(ValueError):

        chronological_split(invalid, 2, 3)


def test_missing_step(sample_transactions):

    invalid = sample_transactions.copy()

    invalid["step"] = invalid["step"].astype(
        "Int64"
    )

    invalid.loc[0, "step"] = pd.NA

    with pytest.raises(ValueError):

        chronological_split(invalid, 2, 3)


def test_single_class_partition(sample_transactions):

    invalid = sample_transactions.copy()

    invalid.loc[
        invalid["step"] == 4,
        "isFraud"
    ] = 1

    with pytest.raises(ValueError):

        chronological_split(invalid, 2, 3)


def test_allow_single_class_partition(
    sample_transactions
):

    modified = sample_transactions.copy()

    modified.loc[
        modified["step"] == 4,
        "isFraud"
    ] = 1

    result = chronological_split(
        modified,
        2,
        3,
        require_both_classes=False
    )

    assert result["test"]["isFraud"].eq(1).all()


def test_modified_target_detected(
    sample_transactions
):

    result = chronological_split(
        sample_transactions, 2, 3
    )

    result["train"].loc[0, "isFraud"] = 1

    with pytest.raises(ValueError):

        validate_split_integrity(
            sample_transactions,
            result
        )