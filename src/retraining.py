"""Replay a drift-triggered retraining and promotion decision on PaySim."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import joblib
import pandas as pd
from xgboost import XGBClassifier

from configs.settings import EXPERIMENT_MANIFEST_PATH, MODELS_DIR, PROJECT_ROOT, RANDOM_STATE, TARGET_COLUMN
from src.artifact_manager import (
    calculate_file_checksum, load_json_artifact, save_json_artifact, verify_file_checksum,
)
from src.baseline_training import select_threshold
from src.drift_monitoring import load_window, score_window
from src.model_evaluation import evaluate_classifier
from src.training_preprocessing import fit_training_preprocessor, transform_model_partition

MIN_EVAL_CLASS = 20
AP_TOLERANCE = 0.0001


def plan_retraining(monitor_run, monitoring, splits, calibration_steps, evaluation_steps, train_steps):
    """Use the first severe completed-window alert in chronological order."""
    alerts = pd.read_csv(monitor_run / "alerts.csv")
    windows = pd.read_csv(monitor_run / "windows.csv")
    severe = alerts.loc[alerts["severity"] == "alert"]
    complete = windows.loc[windows["complete"] & (windows["rows"] > 0)]
    eligible = severe.merge(
        complete[["start_step", "end_step", "labels_available_step"]],
        on=["start_step", "end_step"], validate="many_to_one",
    ).sort_values(["end_step", "start_step"], kind="stable")
    if eligible.empty:
        return None

    trigger = eligible.iloc[0]
    train_end = int(trigger["end_step"])
    delay = monitoring["label_delay_steps"]
    calibration_end = train_end + calibration_steps
    fit_step = max(int(trigger["labels_available_step"]), calibration_end + delay)
    evaluation_end = fit_step + evaluation_steps
    return {
        "trigger": {"start_step": int(trigger["start_step"]), "end_step": train_end,
                    "metric": trigger["metric"], "feature": trigger["feature"]},
        "train": [max(splits["validation"]["start_step"], train_end - train_steps + 1), train_end],
        "calibration": [train_end + 1, calibration_end],
        "fit_step": fit_step,
        "evaluation": [fit_step + 1, evaluation_end],
        "evaluation_labels_available_step": evaluation_end + delay,
    }


def promotion_decision(champion, challenger):
    """Require an improvement without increasing missed frauds or false alerts."""
    ap_gain = challenger["average_precision"] - champion["average_precision"]
    false_positive_delta = challenger["false_positive"] - champion["false_positive"]
    false_negative_delta = challenger["false_negative"] - champion["false_negative"]
    gates = {
        "average_precision_within_tolerance": ap_gain >= -AP_TOLERANCE,
        "no_more_false_alerts": false_positive_delta <= 0,
        "no_more_missed_frauds": false_negative_delta <= 0,
        "meaningful_improvement": (
            ap_gain >= AP_TOLERANCE or false_positive_delta < 0 or false_negative_delta < 0
        ),
    }
    return {"promote": all(gates.values()), "gates": gates, "average_precision_gain": ap_gain,
            "false_positive_delta": false_positive_delta, "false_negative_delta": false_negative_delta}


def evaluate_plan(plan, dataset_path, champion, model_type, challenger_path, cutoff):
    features = champion["features"]
    train = load_window(dataset_path, features, *plan["train"])
    calibration = load_window(dataset_path, features, *plan["calibration"])
    if any(frame[TARGET_COLUMN].nunique() < 2 for frame in (train, calibration)):
        return {"status": "insufficient_training_or_calibration_labels"}

    preprocessor, train_matrix, _ = fit_training_preprocessor(train[features], features, "xgboost")
    labels = train[TARGET_COLUMN]
    positives = int(labels.sum())
    parameters = {
        "objective": "binary:logistic", "tree_method": "hist", "n_estimators": 150,
        "max_depth": 5, "learning_rate": 0.1, "max_bin": 128, "n_jobs": 2,
        "random_state": RANDOM_STATE, "scale_pos_weight": (len(labels) - positives) / positives,
    }
    model = XGBClassifier(**parameters)
    model.fit(train_matrix, labels)
    calibration_matrix = transform_model_partition(preprocessor, calibration[features], "xgboost")
    threshold = select_threshold(calibration[TARGET_COLUMN], model.predict_proba(calibration_matrix)[:, 1])
    challenger = {
        "model": model, "preprocessor": preprocessor, "features": features, "threshold": threshold,
    }

    joblib.dump(challenger, challenger_path, compress=3)
    trained = {
        "challenger_parameters": parameters,
        "challenger_sha256": calculate_file_checksum(challenger_path),
        "challenger_threshold": threshold,
    }
    if cutoff < plan["evaluation_labels_available_step"]:
        return {"status": "awaiting_evaluation_labels", **trained}

    # The holdout is loaded only after training and threshold selection are finished.
    evaluation = load_window(dataset_path, features, *plan["evaluation"])
    labels = evaluation[TARGET_COLUMN]
    positives = int(labels.sum())
    negatives = len(labels) - positives
    counts = {"fraud": positives, "legitimate": negatives}
    if min(positives, negatives) < MIN_EVAL_CLASS:
        return {"status": "insufficient_evaluation_labels", "evaluation_counts": counts, **trained}

    incumbent_scores, _ = score_window(evaluation, champion, model_type)
    challenger_scores, _ = score_window(evaluation, challenger, "xgboost")
    incumbent_metrics = evaluate_classifier(labels, incumbent_scores["fraud_score"], champion["threshold"])
    challenger_metrics = evaluate_classifier(labels, challenger_scores["fraud_score"], threshold)
    decision = promotion_decision(incumbent_metrics, challenger_metrics)
    return {
        **trained,
        "status": "promote_challenger" if decision["promote"] else "retain_champion",
        "decision": decision, "evaluation_counts": counts,
        "champion_metrics": incumbent_metrics, "challenger_metrics": challenger_metrics,
    }


def log_experiment(mlflow, tracking_path, run_id, workspace, result):
    tracking_path = tracking_path.resolve()
    tracking_path.mkdir(parents=True, exist_ok=True)
    client = mlflow.MlflowClient(tracking_uri=f"sqlite:///{tracking_path / 'tracking.db'}")
    name = "FraudGuard Phase 8"
    experiment = client.get_experiment_by_name(name)
    experiment_id = (
        experiment.experiment_id if experiment is not None
        else client.create_experiment(name, artifact_location=(tracking_path / "artifacts").as_uri())
    )
    run = client.create_run(experiment_id, run_name=run_id)
    tracking_id = run.info.run_id
    try:
        for key in ("status", "champion", "monitoring_run", "as_of_step"):
            client.log_param(tracking_id, key, result[key])
        for key, value in result.get("challenger_parameters", {}).items():
            client.log_param(tracking_id, key, value)
        for role in ("champion", "challenger"):
            metrics = result.get(f"{role}_metrics", {})
            for key in ("average_precision", "recall", "false_positive", "false_negative"):
                if key in metrics:
                    client.log_metric(tracking_id, f"{role}_{key}", metrics[key])
        for filename in ("decision.json", "selected_model.json"):
            client.log_artifact(tracking_id, str(workspace / filename))
    except Exception:
        client.set_terminated(tracking_id, status="FAILED")
        raise
    client.set_terminated(tracking_id)
    return tracking_id


def retrain(
    monitor_run, model_run, manifest_path=EXPERIMENT_MANIFEST_PATH,
    output_dir=MODELS_DIR / "retraining", *, calibration_steps=24,
    evaluation_steps=48, train_steps=168, as_of_step=None, mlflow_dir=None,
):
    if min(calibration_steps, evaluation_steps, train_steps) < 1:
        raise ValueError("Training, calibration, and evaluation lengths must be positive.")
    mlflow = None
    if mlflow_dir is not None:
        import mlflow

    monitor_run = Path(monitor_run)
    model_run = Path(model_run)
    monitoring = load_json_artifact(monitor_run / "run_manifest.json")
    incumbent = load_json_artifact(model_run / "run_manifest.json")
    experiment = load_json_artifact(manifest_path)
    manifest_hash = calculate_file_checksum(manifest_path)
    dataset = experiment["dataset"]["processed_dataset"]
    for source in (monitoring, incumbent):
        if source["dataset_sha256"] != dataset["sha256"] or source["phase4_manifest_sha256"] != manifest_hash:
            raise ValueError("Monitoring and model must match the supplied Phase 4 data and manifest.")

    model_role = "challenger" if "challenger" in incumbent else "champion"
    model_hash = incumbent[f"{model_role}_sha256"]
    if model_hash != monitoring["model_sha256"]:
        raise ValueError("The selected model is not the one used in the monitoring run.")
    bundle_path = model_run / f"{model_role}.joblib"
    verify_file_checksum(bundle_path, model_hash)

    cutoff = monitoring["as_of_step"] if as_of_step is None else as_of_step
    if cutoff < monitoring["as_of_step"]:
        raise ValueError("Use a monitoring snapshot from at or before the requested as-of step.")
    plan = plan_retraining(
        monitor_run, monitoring, experiment["splits"], calibration_steps, evaluation_steps, train_steps,
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    run_dir = output_dir / run_id
    with TemporaryDirectory(prefix=".retraining-", dir=output_dir) as staging:
        workspace = Path(staging)
        if plan is None:
            result = {"status": "no_trigger"}
        elif plan["evaluation"][1] > experiment["splits"]["test"]["end_step"]:
            result = {"status": "evaluation_exceeds_available_data"}
        elif cutoff < plan["fit_step"]:
            result = {"status": "awaiting_training_labels"}
        else:
            dataset_path = PROJECT_ROOT / dataset["path"]
            verify_file_checksum(dataset_path, dataset["sha256"])
            result = evaluate_plan(
                plan, dataset_path, joblib.load(bundle_path), incumbent["preprocessing"]["model_type"],
                workspace / "challenger.joblib", cutoff,
            )

        result.update({
            "as_of_step": cutoff, "plan": plan, "champion": incumbent[model_role],
            "champion_sha256": model_hash, "monitoring_run": monitor_run.name,
            "dataset_sha256": dataset["sha256"], "phase4_manifest_sha256": manifest_hash,
            "min_evaluation_rows_per_class": MIN_EVAL_CLASS, "average_precision_tolerance": AP_TOLERANCE,
        })
        promote = result["status"] == "promote_challenger"
        selection = {
            "role": "retrained_challenger" if promote else "incumbent",
            "model_path": "challenger.joblib" if promote else str(bundle_path.resolve()),
            "sha256": result["challenger_sha256"] if promote else model_hash,
            "model_type": "xgboost" if promote else incumbent["preprocessing"]["model_type"],
        }
        save_json_artifact(result, workspace / "decision.json")
        save_json_artifact(selection, workspace / "selected_model.json")
        if mlflow is not None:
            tracking_id = log_experiment(mlflow, Path(mlflow_dir), run_id, workspace, result)
            result["mlflow_run_id"] = tracking_id
            save_json_artifact(result, workspace / "decision.json")
        workspace.rename(run_dir)
    return run_dir


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--monitor-run", type=Path, required=True)
    parser.add_argument("--model-run", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=EXPERIMENT_MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=MODELS_DIR / "retraining")
    parser.add_argument("--calibration-steps", type=int, default=24)
    parser.add_argument("--evaluation-steps", type=int, default=48)
    parser.add_argument("--train-steps", type=int, default=168)
    parser.add_argument("--as-of-step", type=int)
    parser.add_argument("--mlflow-dir", type=Path)
    args = parser.parse_args()
    print(retrain(
        args.monitor_run, args.model_run, args.manifest, args.output_dir,
        calibration_steps=args.calibration_steps, evaluation_steps=args.evaluation_steps,
        train_steps=args.train_steps, as_of_step=args.as_of_step, mlflow_dir=args.mlflow_dir,
    ))


if __name__ == "__main__":
    main()
