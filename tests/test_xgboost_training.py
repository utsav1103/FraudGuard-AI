import json

import numpy as np
import pandas as pd
import pytest

from src import baseline_training, xgboost_training
from src.artifact_manager import calculate_file_checksum, save_preprocessing_artifact
from src.training_preprocessing import fit_training_preprocessor


def test_challenger_run_reuses_splits_and_explains_candidates(tmp_path, monkeypatch):
    for module in (baseline_training, xgboost_training):
        monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    labels = [1, 0, 0, 0, 0, 0] * 20
    frame = pd.DataFrame({
        "step": [1] * 40 + [446] * 40 + [595] * 40,
        "type": ["TRANSFER", "PAYMENT", "CASH_OUT"] * 40,
        "amount": 100. + np.arange(120),
        "oldbalanceOrg": np.where(labels, 800., 300.),
        "isFraud": labels,
    })
    dataset = tmp_path / "features.parquet"
    frame.to_parquet(dataset, index=False)
    configurations = {
        "baseline": ["type", "amount"],
        "enhanced": ["type", "amount", "oldbalanceOrg"],
        "ablation": ["type", "amount"],
    }
    artifacts = {}
    train = frame.loc[frame["step"] <= 445]
    for configuration, features in configurations.items():
        for model_type in ("logistic", "random_forest", "xgboost"):
            key = f"{configuration}_{model_type}"
            pipeline, _, _ = fit_training_preprocessor(train[features], features, model_type)
            path = save_preprocessing_artifact(pipeline, tmp_path / f"{key}.joblib")
            artifacts[key] = {
                "configuration": configuration, "model_type": model_type,
                "artifact_path": path.name, "sha256": calculate_file_checksum(path),
            }
    manifest = tmp_path / "phase4.json"
    experiment = {
        "dataset": {"processed_dataset": {
            "path": dataset.name, "sha256": calculate_file_checksum(dataset),
        }},
        "splits": {
            name: {"rows": len(part), "fraud_count": int(part["isFraud"].sum())}
            for name, (_, part) in zip(
                ("train", "validation", "test"), frame.groupby("step", sort=True), strict=True,
            )
        },
        "feature_configurations": configurations,
        "preprocessing_configurations": artifacts,
    }
    manifest.write_text(json.dumps(experiment))
    baseline = baseline_training.train_baselines(manifest, tmp_path / "baseline")
    run = xgboost_training.train_xgboost(baseline, manifest, tmp_path / "xgb", trees=5, jobs=1)

    comparison = pd.read_csv(run / "validation_comparison.csv")
    candidates = comparison[comparison["model_type"] == "xgboost"]
    assert len(candidates) == 4
    weights = candidates.loc[candidates["weighting"] == "weighted", "scale_pos_weight"]
    assert weights.tolist() == pytest.approx([33 / 7, 33 / 7])
    metadata = json.loads((run / "run_manifest.json").read_text())
    winner = candidates.loc[candidates["average_precision"].idxmax()]
    assert metadata["challenger"] == winner["candidate"]
    assert metadata["challenger_threshold"] == pytest.approx(winner["threshold"])
    assert metadata["challenger_sha256"] == calculate_file_checksum(run / "challenger.joblib")
    test = json.loads((run / "test_comparison.json").read_text())
    assert test["baseline"] == json.loads((baseline / "test_metrics.json").read_text())
    assert test["challenger"]["threshold"] == metadata["challenger_threshold"]
    assert test["challenger"]["rows"] == 40

    for name in candidates["candidate"]:
        attribution = pd.read_csv(run / f"{name}_shap_predictions.csv")
        feature_values = attribution.iloc[:, 6:]
        errors = feature_values.sum(axis=1) + attribution["bias_log_odds"] - attribution["margin_log_odds"]
        assert len(attribution) == 40
        np.testing.assert_allclose(errors, 0, atol=1e-4)
        if name.startswith("ablation_"):
            assert not any("oldbalanceOrg" in feature for feature in feature_values.columns)

    manifest.write_text(json.dumps(experiment, indent=2))
    with pytest.raises(ValueError, match="same Phase 4 dataset and manifest"):
        xgboost_training.train_xgboost(baseline, manifest, tmp_path / "xgb", trees=5, jobs=1)
