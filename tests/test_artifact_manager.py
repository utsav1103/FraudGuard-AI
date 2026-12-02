import numpy as np
import pandas as pd
import pytest

from sklearn.exceptions import NotFittedError

from src.artifact_manager import (
    calculate_file_checksum,
    verify_file_checksum,
    save_json_artifact,
    load_json_artifact,
    save_preprocessing_artifact,
    load_preprocessing_artifact
)

from src.preprocessing import (
    create_preprocessing_pipeline
)


@pytest.fixture
def sample_predictors():

    return pd.DataFrame({

        "type": [
            "TRANSFER",
            "PAYMENT",
            "CASH_OUT"
        ],

        "amount": [
            100.,
            200.,
            300.
        ],

        "oldbalanceOrg": [
            1000.,
            2000.,
            3000.
        ]
    })


@pytest.fixture
def fitted_pipeline(sample_predictors):

    pipeline = create_preprocessing_pipeline(

        feature_columns=[
            "type",
            "amount",
            "oldbalanceOrg"
        ],

        model_type="logistic"
    )

    pipeline.fit(sample_predictors)

    return pipeline

def test_checksum_length(tmp_path):

    path = tmp_path / "sample.txt"

    path.write_text("FraudGuard AI")

    checksum = calculate_file_checksum(path)

    assert len(checksum) == 64


def test_checksum_deterministic(tmp_path):

    path = tmp_path / "sample.txt"

    path.write_text("FraudGuard AI")

    assert (
        calculate_file_checksum(path)
        == calculate_file_checksum(path)
    )


def test_checksum_changes(tmp_path):

    path = tmp_path / "sample.txt"

    path.write_text("original")

    original = calculate_file_checksum(path)

    path.write_text("modified")

    modified = calculate_file_checksum(path)

    assert original != modified


def test_valid_checksum(tmp_path):

    path = tmp_path / "sample.txt"

    path.write_text("test")

    checksum = calculate_file_checksum(path)

    assert verify_file_checksum(
        path,
        checksum
    )


def test_invalid_checksum(tmp_path):

    path = tmp_path / "sample.txt"

    path.write_text("test")

    with pytest.raises(ValueError):

        verify_file_checksum(
            path,
            "incorrect_checksum"
        )

def test_json_roundtrip(tmp_path):

    path = tmp_path / "metadata.json"

    data = {
        "version": "1.0.0",
        "rows": 100
    }

    save_json_artifact(data, path)

    assert load_json_artifact(path) == data


def test_json_directory_creation(tmp_path):

    path = (
        tmp_path
        / "nested"
        / "metadata.json"
    )

    save_json_artifact(
        {"status": "PASSED"},
        path
    )

    assert path.is_file()


def test_missing_json(tmp_path):

    with pytest.raises(FileNotFoundError):

        load_json_artifact(
            tmp_path / "missing.json"
        )


def test_json_overwrite(tmp_path):

    path = tmp_path / "metadata.json"

    save_json_artifact(
        {"version": 1},
        path
    )

    save_json_artifact(
        {"version": 2},
        path
    )

    assert load_json_artifact(path) == {
        "version": 2
    }


def test_invalid_json_preserves_original(tmp_path):

    path = tmp_path / "metadata.json"

    original = {"version": 1}

    save_json_artifact(original, path)

    with pytest.raises(TypeError):

        save_json_artifact(
            {"invalid": object()},
            path
        )

    assert load_json_artifact(path) == original

    assert not path.with_suffix(
        ".json.tmp"
    ).exists()

def test_save_pipeline(
    tmp_path,
    fitted_pipeline
):

    path = tmp_path / "pipeline.joblib"

    save_preprocessing_artifact(
        fitted_pipeline,
        path
    )

    assert path.is_file()


def test_pipeline_roundtrip(
    tmp_path,
    fitted_pipeline,
    sample_predictors
):

    path = tmp_path / "pipeline.joblib"

    save_preprocessing_artifact(
        fitted_pipeline,
        path
    )

    restored = load_preprocessing_artifact(
        path
    )

    np.testing.assert_array_equal(

        fitted_pipeline.transform(
            sample_predictors
        ),

        restored.transform(
            sample_predictors
        )
    )


def test_pipeline_feature_names(
    tmp_path,
    fitted_pipeline
):

    path = tmp_path / "pipeline.joblib"

    save_preprocessing_artifact(
        fitted_pipeline,
        path
    )

    restored = load_preprocessing_artifact(
        path
    )

    np.testing.assert_array_equal(

        fitted_pipeline.get_feature_names_out(),

        restored.get_feature_names_out()
    )


def test_pipeline_checksum(
    tmp_path,
    fitted_pipeline
):

    path = tmp_path / "pipeline.joblib"

    save_preprocessing_artifact(
        fitted_pipeline,
        path
    )

    checksum = calculate_file_checksum(path)

    restored = load_preprocessing_artifact(
        path,
        expected_checksum=checksum
    )

    assert restored is not None


def test_unfitted_pipeline(tmp_path):

    pipeline = create_preprocessing_pipeline(

        feature_columns=["amount"],

        model_type="logistic"
    )

    with pytest.raises(NotFittedError):

        save_preprocessing_artifact(

            pipeline,

            tmp_path / "unfitted.joblib"
        )
def test_missing_checksum_file(tmp_path):

    with pytest.raises(FileNotFoundError):

        calculate_file_checksum(
            tmp_path / "missing.txt"
        )


def test_missing_pipeline(tmp_path):

    with pytest.raises(FileNotFoundError):

        load_preprocessing_artifact(
            tmp_path / "missing.joblib"
        )


def test_pipeline_checksum_mismatch(
    tmp_path,
    fitted_pipeline
):

    path = tmp_path / "pipeline.joblib"

    save_preprocessing_artifact(
        fitted_pipeline,
        path
    )

    with pytest.raises(ValueError):

        load_preprocessing_artifact(

            path,

            expected_checksum="incorrect"
        )


def test_json_rejects_nan(tmp_path):

    with pytest.raises(ValueError):

        save_json_artifact(

            {"value": float("nan")},

            tmp_path / "invalid.json"
        )


def test_pipeline_temporary_file_removed(
    tmp_path,
    fitted_pipeline
):

    path = tmp_path / "pipeline.joblib"

    save_preprocessing_artifact(
        fitted_pipeline,
        path
    )

    assert not path.with_suffix(
        ".joblib.tmp"
    ).exists()