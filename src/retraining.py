"""Replay a drift-triggered retraining and promotion decision on PaySim."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from os.path import relpath
from pathlib import Path
from shutil import copyfile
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
from src.model_selection import resolve_model
from src.training_preprocessing import fit_training_preprocessor, transform_model_partition

MIN_EVAL_CLASS = 20
AP_TOLERANCE = 0.0001
PENDING_STATUSES = {"awaiting_training_labels", "awaiting_evaluation_labels"}


def plan_retraining(
    monitor_run, monitoring, splits, calibration_steps, evaluation_steps, train_steps, *, after_step=0,
):
    """Use the first severe completed-window alert in chronological order."""
    alerts = pd.read_csv(monitor_run / "alerts.csv")
    windows = pd.read_csv(monitor_run / "windows.csv")
    severe = alerts.loc[(alerts["severity"] == "alert") & (alerts["start_step"] > after_step)]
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


def fit_challenger(plan, dataset_path, champion, challenger_path):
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
    return trained


def evaluate_plan(plan, dataset_path, champion, model_type, challenger_path, cutoff, previous_run, previous):
    if previous and previous["status"] == "awaiting_evaluation_labels":
        saved = previous_run / "challenger.joblib"
        verify_file_checksum(saved, previous["challenger_sha256"])
        copyfile(saved, challenger_path)
        trained = {
            key: previous[key] for key in ("challenger_parameters", "challenger_sha256", "challenger_threshold")
        }
    else:
        trained = fit_challenger(plan, dataset_path, champion, challenger_path)
        if "status" in trained:
            return trained
    if cutoff < plan["evaluation_labels_available_step"]:
        return {"status": "awaiting_evaluation_labels", **trained}

    # The holdout is loaded only after training and threshold selection are finished.
    evaluation = load_window(dataset_path, champion["features"], *plan["evaluation"])
    labels = evaluation[TARGET_COLUMN]
    positives = int(labels.sum())
    negatives = len(labels) - positives
    counts = {"fraud": positives, "legitimate": negatives}
    if min(positives, negatives) < MIN_EVAL_CLASS:
        return {"status": "insufficient_evaluation_labels", "evaluation_counts": counts, **trained}

    incumbent_scores, _ = score_window(evaluation, champion, model_type)
    challenger = joblib.load(challenger_path)
    challenger_scores, _ = score_window(evaluation, challenger, "xgboost")
    incumbent_metrics = evaluate_classifier(labels, incumbent_scores["fraud_score"], champion["threshold"])
    challenger_metrics = evaluate_classifier(labels, challenger_scores["fraud_score"], challenger["threshold"])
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
    evaluation_steps=48, train_steps=168, as_of_step=None, mlflow_dir=None, previous_run=None,
):
    if min(calibration_steps, evaluation_steps, train_steps) < 1:
        raise ValueError("Training, calibration, and evaluation lengths must be positive.")
    mlflow = None
    if mlflow_dir is not None:
        import mlflow

    monitor_run = Path(monitor_run)
    model_run = Path(model_run)
    monitoring = load_json_artifact(monitor_run / "run_manifest.json")
    incumbent = resolve_model(model_run)
    experiment = load_json_artifact(manifest_path)
    manifest_hash = calculate_file_checksum(manifest_path)
    dataset = experiment["dataset"]["processed_dataset"]
    for dataset_hash, phase4_hash in (
        (monitoring["dataset_sha256"], monitoring["phase4_manifest_sha256"]),
        (incumbent.dataset_sha256, incumbent.phase4_manifest_sha256),
    ):
        if dataset_hash != dataset["sha256"] or phase4_hash != manifest_hash:
            raise ValueError("Monitoring and model must match the supplied Phase 4 data and manifest.")
    if incumbent.sha256 != monitoring["model_sha256"]:
        raise ValueError("The selected model is not the one used in the monitoring run.")
    verify_file_checksum(incumbent.path, incumbent.sha256)

    cutoff = monitoring["as_of_step"] if as_of_step is None else as_of_step
    if cutoff < monitoring["as_of_step"]:
        raise ValueError("Use a monitoring snapshot from at or before the requested as-of step.")
    after_step = incumbent.effective_after_step or 0
    if previous_run is None and (model_run / "selected_model.json").is_file():
        previous_run = model_run
    previous = None
    if previous_run is not None:
        previous_run = Path(previous_run)
        previous = load_json_artifact(previous_run / "decision.json")
        prior_selection = resolve_model(previous_run)
        if (prior_selection.sha256 != incumbent.sha256
                or prior_selection.dataset_sha256 != incumbent.dataset_sha256
                or prior_selection.phase4_manifest_sha256 != incumbent.phase4_manifest_sha256):
            raise ValueError("The previous decision must select the current incumbent and match its dataset.")
        if cutoff < previous["as_of_step"]:
            raise ValueError("The as-of step cannot move backward from the previous decision.")
        after_step = max(after_step, previous.get("processed_through_step", 0))
        if previous["status"] not in PENDING_STATUSES and previous["plan"] is not None:
            after_step = max(after_step, previous["as_of_step"])

    if previous and previous["status"] in PENDING_STATUSES:
        plan = previous["plan"]
    else:
        plan = plan_retraining(
            monitor_run, monitoring, experiment["splits"], calibration_steps, evaluation_steps, train_steps,
            after_step=after_step,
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
                plan, dataset_path, joblib.load(incumbent.path), incumbent.model_type,
                workspace / "challenger.joblib", cutoff, previous_run, previous,
            )

        if plan is not None and result["status"] not in PENDING_STATUSES:
            after_step = cutoff
        result.update({
            "as_of_step": cutoff, "plan": plan, "champion": incumbent.name,
            "champion_sha256": incumbent.sha256, "monitoring_run": monitor_run.name,
            "processed_through_step": after_step,
            "previous_run": previous_run.name if previous_run is not None else None,
            "dataset_sha256": dataset["sha256"], "phase4_manifest_sha256": manifest_hash,
            "min_evaluation_rows_per_class": MIN_EVAL_CLASS, "average_precision_tolerance": AP_TOLERANCE,
        })
        promote = result["status"] == "promote_challenger"
        selection = {
            "role": "retrained_challenger" if promote else "incumbent",
            "model_path": "challenger.joblib" if promote else relpath(incumbent.path, run_dir.resolve()),
            "sha256": result["challenger_sha256"] if promote else incumbent.sha256,
            "model_type": "xgboost" if promote else incumbent.model_type,
            "model_name": "retrained_xgboost" if promote else incumbent.name,
            "reference_split": incumbent.reference_split,
            "effective_after_step": incumbent.effective_after_step,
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
    parser.add_argument("--previous-run", type=Path)
    args = parser.parse_args()
    print(retrain(
        args.monitor_run, args.model_run, args.manifest, args.output_dir,
        calibration_steps=args.calibration_steps, evaluation_steps=args.evaluation_steps,
        train_steps=args.train_steps, as_of_step=args.as_of_step, mlflow_dir=args.mlflow_dir,
        previous_run=args.previous_run,
    ))


if __name__ == "__main__":
    main()
