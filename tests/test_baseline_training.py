import json

import joblib
import pandas as pd
import pytest

from src import baseline_training
from src.artifact_manager import calculate_file_checksum, save_preprocessing_artifact
from src.training_preprocessing import fit_training_preprocessor


def test_baseline_training_publishes_comparison_and_frozen_champion(tmp_path, monkeypatch):
    features = ["type", "amount", "oldbalanceOrg"]
    frame = pd.DataFrame({
        "step": [1] * 60 + [446] * 60 + [595] * 60,
        "type": ["TRANSFER", "PAYMENT", "CASH_OUT"] * 60,
        "amount": [100., 200., 300.] * 60,
        "oldbalanceOrg": [200., 500., 400.] * 60,
        "isFraud": [1, 0, 0] * 60,
    })
    dataset_path = tmp_path / "features.parquet"
    frame.to_parquet(dataset_path, index=False)
    monkeypatch.setattr(baseline_training, "PROJECT_ROOT", tmp_path)
    preprocessors = {}
    configurations = dict.fromkeys(("baseline", "enhanced", "ablation"), features)
    for model_type in ("logistic", "random_forest"):
        pipeline, _, _ = fit_training_preprocessor(
            frame.loc[frame["step"] == 1, features], features, model_type,
        )
        artifact_path = save_preprocessing_artifact(pipeline, tmp_path / f"{model_type}.joblib")
        for configuration in configurations:
            preprocessors[f"{configuration}_{model_type}"] = {
                "artifact_path": artifact_path.name,
                "sha256": calculate_file_checksum(artifact_path),
            }

    manifest_file = tmp_path / "phase4.json"
    manifest_file.write_text(json.dumps({
        "dataset": {"processed_dataset": {
            "path": dataset_path.name, "sha256": calculate_file_checksum(dataset_path),
        }},
        "splits": {split: {"rows": 60, "fraud_count": 20}
                   for split in ("train", "validation", "test")},
        "feature_configurations": configurations,
        "preprocessing_configurations": preprocessors,
    }))
    run_dir = baseline_training.train_baselines(manifest_file, tmp_path / "runs")
    comparison = pd.read_csv(run_dir / "validation_comparison.csv")
    assert len(comparison) == comparison["experiment"].nunique() == 13
    dummy = comparison.set_index("experiment").loc["dummy_baseline"]
    assert dummy["average_precision"] == pytest.approx(1 / 3)

    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    champion = comparison[comparison["experiment"] != "dummy_baseline"].iloc[0]
    assert manifest["champion"] == champion["experiment"]
    assert manifest["champion_threshold"] == pytest.approx(champion["threshold"])
    bundle_path = run_dir / "champion.joblib"
    assert manifest["champion_sha256"] == calculate_file_checksum(bundle_path)
    bundle = joblib.load(bundle_path)
    test_rows = frame.loc[frame["step"] == 595]
    predictions = bundle["model"].predict_proba(
        bundle["preprocessor"].transform(test_rows[bundle["features"]]),
    )[:, 1]
    metrics = json.loads((run_dir / "test_metrics.json").read_text())
    assert metrics == baseline_training.evaluate(test_rows["isFraud"], predictions, bundle["threshold"])
