import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src import drift_monitoring
from src.artifact_manager import calculate_file_checksum
from src.training_preprocessing import fit_training_preprocessor


def test_psi_tracks_constant_values_unknown_categories_and_missing():
    reference = pd.DataFrame({"amount": [5., 5., np.nan], "type": ["PAYMENT", "PAYMENT", None]})
    profiles = drift_monitoring.build_profiles(reference)
    for feature, profile in profiles.items():
        assert drift_monitoring.population_stability_index(
            profile["counts"], drift_monitoring.distribution_counts(reference[feature], profile),
        ) == 0

    amounts = drift_monitoring.distribution_counts(pd.Series([4., 5., 6., np.nan]), profiles["amount"])
    assert amounts == [1, 1, 1, 1]
    types = drift_monitoring.distribution_counts(
        pd.Series(["PAYMENT", "TRANSFER", None]), profiles["type"],
    )
    assert types == [1, 1, 1]
    assert drift_monitoring.population_stability_index(profiles["type"]["counts"], types) > 0.25


@pytest.mark.parametrize("model_role,model_type", [("champion", "logistic"), ("challenger", "xgboost")])
def test_monitor_replays_windows_and_releases_delayed_labels(tmp_path, monkeypatch, model_role, model_type):
    monkeypatch.setattr(drift_monitoring, "PROJECT_ROOT", tmp_path)
    features = ["type", "amount"]
    history = pd.DataFrame({
        "step": [594] * 120, "type": ["PAYMENT"] * 120,
        "amount": [1., 20.] * 60, "isFraud": [0, 1] * 60,
    })
    test_rows = pd.DataFrame({
        "step": np.repeat([595, 597], 120),
        "type": ["TRANSFER"] * 240,
        "amount": [100.] * 240,
        "isFraud": [0] * 120 + [0, 1] * 60,
    })
    dataset_path = tmp_path / "features.parquet"
    pd.concat([history, test_rows], ignore_index=True).to_parquet(dataset_path)
    dataset_hash = calculate_file_checksum(dataset_path)
    experiment = {
        "dataset": {"processed_dataset": {"path": dataset_path.name, "sha256": dataset_hash}},
        "splits": {
            "validation": {"start_step": 594, "end_step": 594, "rows": 120, "fraud_count": 60},
            "test": {"start_step": 595, "end_step": 598, "rows": 240, "fraud_count": 60},
        },
    }
    manifest_path = tmp_path / "experiment.json"
    manifest_path.write_text(json.dumps(experiment))
    preprocessor, matrix, _ = fit_training_preprocessor(history[features], features, model_type)
    estimator = (LogisticRegression() if model_type == "logistic"
                 else XGBClassifier(n_estimators=3, max_depth=2, n_jobs=1))
    estimator.fit(matrix, history["isFraud"])
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    model_path = model_dir / f"{model_role}.joblib"
    joblib.dump({
        "model": estimator, "preprocessor": preprocessor, "features": features, "threshold": 0.5,
    }, model_path)
    (model_dir / "run_manifest.json").write_text(json.dumps({
        model_role: "example",
        f"{model_role}_sha256": calculate_file_checksum(model_path),
        "preprocessing": {"model_type": model_type},
        "dataset_sha256": dataset_hash,
        "phase4_manifest_sha256": calculate_file_checksum(manifest_path),
    }))

    report = drift_monitoring.monitor(
        model_dir, manifest_path, tmp_path / "reports", window_steps=2, label_delay_steps=2,
    )
    windows = pd.read_csv(report / "windows.csv")
    assert windows["start_step"].tolist() == [595, 597]
    assert windows["label_status"].tolist() == ["available", "pending"]
    assert windows.loc[0, "fraud_count"] == 0
    assert pd.isna(windows.loc[0, "average_precision"])
    assert pd.isna(windows.loc[0, "recall"])
    assert pd.isna(windows.loc[1, "fraud_count"])
    assert windows["alert_count"].notna().all()
    assert windows["score_psi"].notna().all()
    alerts = pd.read_csv(report / "alerts.csv")
    assert ((alerts["feature"] == "type") & (alerts["severity"] == "alert")).any()

    partial = drift_monitoring.monitor(
        model_dir, manifest_path, tmp_path / "reports",
        window_steps=2, label_delay_steps=2, as_of_step=595,
    )
    assert not pd.read_csv(partial / "windows.csv").loc[0, "complete"]
    assert pd.read_csv(partial / "alerts.csv").empty

    matured = drift_monitoring.monitor(
        model_dir, manifest_path, tmp_path / "reports",
        window_steps=2, label_delay_steps=2, as_of_step=600,
    )
    assert pd.read_csv(matured / "windows.csv")["fraud_count"].tolist() == [0, 60]

    with model_path.open("ab") as model_file:
        model_file.write(b"changed")
    with pytest.raises(ValueError, match="Checksum mismatch"):
        drift_monitoring.monitor(model_dir, manifest_path, tmp_path / "reports")
