import hashlib
import json
import logging

from pathlib import Path

import joblib

from sklearn.utils.validation import check_is_fitted

logger = logging.getLogger(__name__)

def calculate_file_checksum(
    file_path: str | Path
) -> str:
    """
    Calculate the SHA-256 checksum of a file.
    """

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"File not found: {file_path}"
        )

    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:

        for chunk in iter(
            lambda: file.read(1024 * 1024),
            b""
        ):
            sha256.update(chunk)

    return sha256.hexdigest()

def verify_file_checksum(
    file_path,
    expected_checksum
) -> bool:
    """
    Verify file integrity against an expected checksum.
    """

    actual_checksum = calculate_file_checksum(
        file_path
    )

    if actual_checksum != expected_checksum:
        raise ValueError(
            f"Checksum mismatch: {file_path}"
        )

    return True

def save_json_artifact(
    data: dict,
    file_path
) -> Path:
    """
    Save JSON metadata using atomic replacement.
    """

    file_path = Path(file_path)

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = file_path.with_suffix(
        file_path.suffix + ".tmp"
    )

    try:

        with open(
            temporary_path,
            "w",
            encoding="utf-8"
        ) as file:

            json.dump(
                data,
                file,
                indent=4,
                allow_nan=False
            )

        temporary_path.replace(file_path)

    finally:

        if temporary_path.exists():
            temporary_path.unlink()

    logger.info(
        "JSON artifact saved: %s",
        file_path
    )

    return file_path

def load_json_artifact(file_path) -> dict:
    """
    Load JSON metadata.
    """

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Artifact not found: {file_path}"
        )

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)
def save_preprocessing_artifact(
    pipeline,
    file_path
) -> Path:
    """
    Save a fitted preprocessing pipeline.
    """

    # Explicitly validate the fitted preprocessor
    check_is_fitted(
        pipeline.named_steps["preprocessor"],
        attributes=["transformers_"]
    )

    file_path = Path(file_path)

    file_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temporary_path = file_path.with_suffix(
        file_path.suffix + ".tmp"
    )

    try:

        joblib.dump(
            pipeline,
            temporary_path,
            compress=3
        )

        temporary_path.replace(file_path)

    finally:

        if temporary_path.exists():
            temporary_path.unlink()

    logger.info(
        "Preprocessing artifact saved: %s",
        file_path
    )

    return file_path

def load_preprocessing_artifact(
    file_path,
    expected_checksum=None
):
    """
    Load a trusted fitted preprocessing pipeline.
    """

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Artifact not found: {file_path}"
        )

    if expected_checksum is not None:

        verify_file_checksum(
            file_path,
            expected_checksum
        )

    pipeline = joblib.load(file_path)

    # Explicitly validate the fitted preprocessor
    check_is_fitted(
        pipeline.named_steps["preprocessor"],
        attributes=["transformers_"]
    )

    return pipeline