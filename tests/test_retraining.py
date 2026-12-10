import json

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier

from src import retraining
from src.artifact_manager import calculate_file_checksum
from src.training_preprocessing import fit_training_preprocessor


def test_promotion_rejects_more_false_alerts_and_ties():
    baseline = {"average_precision": 0.9, "false_positive": 1, "false_negative": 3}
    assert not retraining.promotion_decision(baseline, baseline)["promote"]
    assert not retraining.promotion_decision(
        baseline, dict(baseline, average_precision=1., false_positive=2, false_negative=0),
    )["promote"]
    assert retraining.promotion_decision(baseline, dict(baseline, false_negative=2))["promote"]


def test_alert_replay_waits_for_holdout_labels_and_keeps_incumbent_bundle(tmp_path, monkeypatch):
    monkeypatch.setattr(retraining, "PROJECT_ROOT", tmp_path)
    features = ["type", "amount"]
    labels = np.tile([0, 1], 30 * 9)
    frame = pd.DataFrame({
        "step": np.repeat(np.arange(1, 10), 60),
        "type": "PAYMENT",
        "amount": np.where(labels, 1000., 5.),
        "isFraud": labels,
    })
    dataset = tmp_path / "features.parquet"
    frame.to_parquet(dataset)
    dataset_hash = calculate_file_checksum(dataset)
    manifest = tmp_path / "phase4.json"
    manifest.write_text(json.dumps({
        "dataset": {"processed_dataset": {"path": dataset.name, "sha256": dataset_hash}},
        "splits": {"validation": {"start_step": 1}, "test": {"end_step": 9}},
    }))
    provenance = {"dataset_sha256": dataset_hash, "phase4_manifest_sha256": calculate_file_checksum(manifest)}

    train = frame.loc[frame["step"] == 1]
    preprocessor, matrix, _ = fit_training_preprocessor(train[features], features, "logistic")
    model = DummyClassifier(strategy="prior").fit(matrix, train["isFraud"])
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    model_path = model_dir / "champion.joblib"
    joblib.dump({"model": model, "preprocessor": preprocessor, "features": features, "threshold": 0.9}, model_path)
    model_hash = calculate_file_checksum(model_path)
    (model_dir / "run_manifest.json").write_text(json.dumps({
        **provenance, "champion": "previous_model", "champion_sha256": model_hash,
        "preprocessing": {"model_type": "logistic"},
    }))

    monitor_dir = tmp_path / "monitor"
    monitor_dir.mkdir()
    (monitor_dir / "run_manifest.json").write_text(json.dumps({
        **provenance, "model_sha256": model_hash, "label_delay_steps": 1, "as_of_step": 7,
    }))
    (monitor_dir / "windows.csv").write_text(
        "start_step,end_step,labels_available_step,complete,rows\n2,3,4,True,120\n",
    )
    alerts_path = monitor_dir / "alerts.csv"
    alerts_path.write_text("start_step,end_step,severity,metric,feature\n2,3,alert,psi,amount\n")

    pending = retraining.retrain(
        monitor_dir, model_dir, manifest, tmp_path / "runs", calibration_steps=1, evaluation_steps=2,
        as_of_step=7,
    )
    pending_decision = json.loads((pending / "decision.json").read_text())
    assert pending_decision["status"] == "awaiting_evaluation_labels"
    assert "challenger_metrics" not in pending_decision
    assert json.loads((pending / "selected_model.json").read_text())["role"] == "incumbent"

    completed = retraining.retrain(
        monitor_dir, model_dir, manifest, tmp_path / "runs", calibration_steps=1, evaluation_steps=2,
        as_of_step=8,
    )
    result = json.loads((completed / "decision.json").read_text())
    assert result["plan"]["train"] == [1, 3]
    assert result["plan"]["calibration"] == [4, 4]
    assert result["plan"]["fit_step"] == 5
    assert result["plan"]["evaluation"] == [6, 7]
    assert result["evaluation_counts"] == {"fraud": 60, "legitimate": 60}
    assert result["status"] == "promote_challenger"
    selected = json.loads((completed / "selected_model.json").read_text())
    assert selected["role"] == "retrained_challenger"
    assert selected["sha256"] == calculate_file_checksum(completed / selected["model_path"])
    assert model_hash == calculate_file_checksum(model_path)

    alerts_path.write_text("start_step,end_step,severity,metric,feature\n2,3,warning,psi,amount\n")
    skipped = retraining.retrain(
        monitor_dir, model_dir, manifest, tmp_path / "runs", calibration_steps=1, evaluation_steps=2,
    )
    assert json.loads((skipped / "decision.json").read_text())["status"] == "no_trigger"
    assert not (skipped / "challenger.joblib").exists()
