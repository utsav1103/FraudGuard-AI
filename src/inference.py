"""Shared scoring contract for HTTP and Kafka."""

import math
from threading import Lock

import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, StrictInt, StrictStr

from configs.settings import BINARY_FEATURES, CYCLICAL_FEATURES, TRANSACTION_TYPES
from src.artifact_manager import verify_file_checksum
from src.model_evaluation import probabilities_to_predictions
from src.model_selection import resolve_model
from src.training_preprocessing import transform_model_partition


class Transaction(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    transaction_id: str = Field(min_length=1, max_length=200)
    step: int | None = Field(default=None, strict=True, ge=1)
    features: dict[str, StrictStr | StrictInt | StrictFloat | None]


class InvalidFeatures(ValueError):
    """The request does not match the selected model's input contract."""


class Scorer:
    def __init__(self, run):
        self.selected = resolve_model(run)
        verify_file_checksum(self.selected.path, self.selected.sha256)
        bundle = joblib.load(self.selected.path)
        self.features = tuple(bundle["features"])
        self.threshold = float(bundle["threshold"])
        self.preprocessor = bundle["preprocessor"]
        self.model = bundle["model"]
        self.lock = Lock()
        if list(self.features) != self.preprocessor.feature_names_in_.tolist():
            raise ValueError("The model bundle's feature order does not match its fitted preprocessor.")
        if list(self.model.classes_) != [0, 1]:
            raise ValueError("The selected model must expose classes [0, 1].")
        probabilities_to_predictions([0.5], self.threshold)

    def describe(self):
        return {
            "name": self.selected.name,
            "sha256": self.selected.sha256,
            "model_type": self.selected.model_type,
            "threshold": self.threshold,
            "features": list(self.features),
        }

    def predict(self, transaction):
        provided = transaction.features
        missing = sorted(set(self.features) - provided.keys())
        extra = sorted(provided.keys() - set(self.features))
        if missing or extra:
            raise InvalidFeatures(f"Missing features: {missing}. Unexpected features: {extra}.")
        row = {}
        for name in self.features:
            value = provided[name]
            if name == "type":
                if value not in TRANSACTION_TYPES:
                    raise InvalidFeatures("type must be one of the supported PaySim transaction types.")
                row[name] = value
            else:
                if value is not None and (
                    not isinstance(value, (int, float)) or abs(value) > 3.4e38 or not math.isfinite(value)
                ):
                    raise InvalidFeatures(f"{name} must be a finite float32-range number or null.")
                if name in BINARY_FEATURES and value not in (0, 1):
                    raise InvalidFeatures(f"{name} must be 0 or 1.")
                if name in CYCLICAL_FEATURES and (value is None or not -1 <= value <= 1):
                    raise InvalidFeatures(f"{name} must be between -1 and 1.")
                row[name] = float("nan") if value is None else float(value)

        # The fitted preprocessor and estimator are shared by concurrent HTTP requests.
        with self.lock:
            try:
                matrix = transform_model_partition(
                    self.preprocessor, pd.DataFrame([row]), self.selected.model_type,
                )
            except ValueError as error:
                raise InvalidFeatures("The values could not be transformed by the fitted preprocessor.") from error
            scores = self.model.predict_proba(matrix)[:, 1]
        alert = probabilities_to_predictions(scores, self.threshold)[0]
        return {
            "transaction_id": transaction.transaction_id,
            "step": transaction.step,
            "fraud_score": float(scores[0]),
            "alert": bool(alert),
            "threshold": self.threshold,
            "model": self.selected.name,
            "model_sha256": self.selected.sha256,
        }
