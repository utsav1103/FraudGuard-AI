"""Replay PaySim test windows with a frozen model and delayed label availability."""

from argparse import ArgumentParser
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd

from configs.settings import EXPERIMENT_MANIFEST_PATH, PROJECT_ROOT, REPORTS_DIR, TARGET_COLUMN, TIME_COLUMN
from src.artifact_manager import (
    calculate_file_checksum, load_json_artifact, save_json_artifact, verify_file_checksum,
)
from src.data_loader import load_feature_dataset
from src.model_evaluation import evaluate_classifier, probabilities_to_predictions
from src.model_selection import resolve_model
from src.training_preprocessing import transform_model_partition

SCORE_COLUMN = "fraud_score"
MIN_WINDOW_ROWS = 100
MIN_FRAUD_FOR_ALERT = 10
RECALL_DROP = 0.10
PSI_WARNING = 0.10
PSI_ALERT = 0.25


def numeric_values(values):
    return values.to_numpy(dtype=np.float64, na_value=np.nan)


def distribution_counts(values, profile):
    """Count observations using reference bins and explicit missing/unknown buckets."""
    if profile["kind"] == "categorical":
        groups = pd.Categorical(values, categories=profile["categories"]).codes
        counts = np.bincount(groups[groups >= 0], minlength=len(profile["categories"]))
        unknown = int(((groups == -1) & values.notna().to_numpy()).sum())
        return [*counts.tolist(), unknown, int(values.isna().sum())]

    array = numeric_values(values)
    finite = np.isfinite(array)
    edges = profile["edges"]
    groups = np.searchsorted(edges, array[finite], side="right")
    return [*np.bincount(groups, minlength=len(edges) + 1).tolist(), int((~finite).sum())]


def build_profiles(reference):
    """Freeze feature and score distributions using only the validation reference."""
    profiles = {}
    for column, values in reference.items():
        if pd.api.types.is_numeric_dtype(values):
            array = numeric_values(values)
            finite = array[np.isfinite(array)]
            edges = []
            if finite.size:
                edges = np.unique(np.quantile(finite, np.linspace(0, 1, 11))).tolist()
                # Preserve a separate upper-tail bin, including for constant features.
                edges[-1:] = [edges[-1], float(np.nextafter(edges[-1], np.inf))]
            profile = {"kind": "numeric", "edges": edges}
        else:
            profile = {"kind": "categorical", "categories": sorted(values.dropna().unique().tolist())}

        profile["counts"] = distribution_counts(values, profile)
        profiles[column] = profile
    return profiles


def population_stability_index(reference_counts, current_counts):
    reference = np.asarray(reference_counts, dtype=float)
    current = np.asarray(current_counts, dtype=float)
    # Smooth proportions before taking logarithms and renormalize each distribution.
    reference = np.maximum(reference / reference.sum(), 1e-6)
    current = np.maximum(current / current.sum(), 1e-6)
    reference /= reference.sum()
    current /= current.sum()
    return float(np.sum((current - reference) * np.log(current / reference)))


def load_window(dataset_path, features, start, end):
    return load_feature_dataset(
        dataset_path, columns=[TIME_COLUMN, *features, TARGET_COLUMN],
        filters=[(TIME_COLUMN, ">=", start), (TIME_COLUMN, "<=", end)],
    )


def score_window(frame, bundle, model_type):
    features = frame.loc[:, bundle["features"]].copy()
    matrix = transform_model_partition(bundle["preprocessor"], features, model_type)
    scores = bundle["model"].predict_proba(matrix)[:, 1]
    predicted = probabilities_to_predictions(scores, bundle["threshold"])
    features[SCORE_COLUMN] = scores
    return features, predicted


def monitor(
    model_run, manifest_path=EXPERIMENT_MANIFEST_PATH, output_dir=REPORTS_DIR / "drift_monitoring",
    *, window_steps=24, label_delay_steps=24, as_of_step=None,
):
    """Monitor complete or provisional test windows using a saved model or a Phase 8 selection."""
    if window_steps < 1 or label_delay_steps < 0:
        raise ValueError("Window size must be positive and label delay must be nonnegative.")

    selected = resolve_model(model_run)
    experiment = load_json_artifact(manifest_path)
    dataset = experiment["dataset"]["processed_dataset"]
    manifest_hash = calculate_file_checksum(manifest_path)
    if (selected.dataset_sha256 != dataset["sha256"]
            or selected.phase4_manifest_sha256 != manifest_hash):
        raise ValueError("Monitoring must use the model's original Phase 4 dataset and manifest.")
    verify_file_checksum(selected.path, selected.sha256)
    bundle = joblib.load(selected.path)
    model_type = selected.model_type
    features = bundle["features"]

    dataset_path = PROJECT_ROOT / dataset["path"]
    verify_file_checksum(dataset_path, dataset["sha256"])
    reference_split = selected.reference_split or experiment["splits"]["validation"]
    test_split = experiment["splits"]["test"]
    first_step = test_split["start_step"]
    if selected.effective_after_step is not None:
        first_step = max(first_step, selected.effective_after_step + 1)
    if reference_split["end_step"] >= first_step:
        raise ValueError("Monitoring windows must start after the reference period.")
    if as_of_step is None:
        as_of_step = max(test_split["end_step"], first_step - 1)
    if as_of_step < first_step - int(selected.effective_after_step is not None):
        raise ValueError("The as-of step precedes the model's monitoring period.")

    reference_frame = load_window(
        dataset_path, features, reference_split["start_step"], reference_split["end_step"],
    )
    if (len(reference_frame) != reference_split["rows"]
            or int(reference_frame[TARGET_COLUMN].sum()) != reference_split["fraud_count"]):
        raise ValueError("Reference rows or fraud count do not match the reference metadata.")
    reference, _ = score_window(reference_frame, bundle, model_type)
    profiles = build_profiles(reference)
    threshold = float(bundle["threshold"])
    reference_metrics = evaluate_classifier(reference_frame[TARGET_COLUMN], reference[SCORE_COLUMN], threshold)
    del reference_frame, reference

    summaries = []
    distributions = []
    alerts = []
    for start in range(first_step, min(as_of_step, test_split["end_step"]) + 1, window_steps):
        scheduled_end = min(start + window_steps - 1, test_split["end_step"])
        end = min(scheduled_end, as_of_step)
        frame = load_window(dataset_path, features, start, end)
        summary = {
            "start_step": start, "end_step": end, "scheduled_end_step": scheduled_end,
            "rows": len(frame), "complete": end == scheduled_end,
            "labels_available_step": scheduled_end + label_delay_steps,
            "label_status": "empty",
            "alert_count": None, "alert_rate": None, "score_psi": None, "fraud_count": None,
            **dict.fromkeys(reference_metrics),
            "threshold": threshold,
        }
        summaries.append(summary)
        if frame.empty:
            continue

        signals, predicted = score_window(frame, bundle, model_type)
        summary.update(alert_count=int(predicted.sum()), alert_rate=float(predicted.mean()))
        for column, profile in profiles.items():
            counts = distribution_counts(signals[column], profile)
            status = "insufficient_rows"
            psi = None
            if len(frame) >= MIN_WINDOW_ROWS and reference_split["rows"] >= MIN_WINDOW_ROWS:
                psi = population_stability_index(profile["counts"], counts)
                status = "alert" if psi >= PSI_ALERT else "warning" if psi >= PSI_WARNING else "stable"
                if status in {"warning", "alert"} and summary["complete"]:
                    alerts.append({
                        "start_step": start, "end_step": end, "severity": status,
                        "metric": "psi", "feature": column, "value": psi,
                        "threshold": PSI_ALERT if status == "alert" else PSI_WARNING,
                    })
            distributions.append({
                "start_step": start, "end_step": end, "feature": column,
                "rows": len(frame), "psi": psi, "status": status, "complete": summary["complete"],
            })
            if column == SCORE_COLUMN:
                summary["score_psi"] = psi

        summary["label_status"] = "pending"
        if as_of_step >= summary["labels_available_step"]:
            metrics = evaluate_classifier(frame[TARGET_COLUMN], signals[SCORE_COLUMN], threshold)
            fraud_count = metrics["true_positive"] + metrics["false_negative"]
            if fraud_count == 0:
                metrics["recall"] = None
            summary.update(metrics, fraud_count=fraud_count, label_status="available")
            if fraud_count >= MIN_FRAUD_FOR_ALERT:
                recall_drop = reference_metrics["recall"] - metrics["recall"]
                if recall_drop >= RECALL_DROP:
                    alerts.append({
                        "start_step": start, "end_step": end, "severity": "alert",
                        "metric": "recall_drop", "feature": SCORE_COLUMN,
                        "value": recall_drop, "threshold": RECALL_DROP,
                    })

    if (first_step == test_split["start_step"] and as_of_step >= test_split["end_step"]
            and sum(row["rows"] for row in summaries) != test_split["rows"]):
        raise ValueError("Monitoring rows do not match the Phase 4 test split.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    run_dir = output_dir / run_id
    with TemporaryDirectory(prefix=".monitor-", dir=output_dir) as staging:
        workspace = Path(staging)
        window_columns = [
            "start_step", "end_step", "scheduled_end_step", "rows", "complete",
            "labels_available_step", "label_status", "alert_count", "alert_rate", "score_psi",
            "fraud_count", *reference_metrics,
        ]
        pd.DataFrame(summaries, columns=window_columns).to_csv(workspace / "windows.csv", index=False)
        pd.DataFrame(distributions, columns=[
            "start_step", "end_step", "feature", "rows", "psi", "status", "complete",
        ]).to_csv(workspace / "feature_drift.csv", index=False)
        pd.DataFrame(alerts, columns=[
            "start_step", "end_step", "severity", "metric", "feature", "value", "threshold",
        ]).to_csv(workspace / "alerts.csv", index=False)
        save_json_artifact(
            {"split": reference_split, "profiles": profiles, "metrics": reference_metrics},
            workspace / "reference.json",
        )
        save_json_artifact({
            "model": selected.name,
            "model_sha256": selected.sha256,
            "first_monitoring_step": first_step,
            "dataset_sha256": dataset["sha256"],
            "phase4_manifest_sha256": manifest_hash,
            "threshold": threshold,
            "as_of_step": as_of_step,
            "window_steps": window_steps,
            "label_delay_steps": label_delay_steps,
            "min_psi_rows": MIN_WINDOW_ROWS,
            "psi_warning": PSI_WARNING,
            "psi_alert": PSI_ALERT,
            "min_fraud_for_recall_alert": MIN_FRAUD_FOR_ALERT,
            "recall_drop_alert": RECALL_DROP,
            "windows": len(summaries),
            "alerts": len(alerts),
        }, workspace / "run_manifest.json")
        workspace.rename(run_dir)
    return run_dir


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-run", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=EXPERIMENT_MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=REPORTS_DIR / "drift_monitoring")
    parser.add_argument("--window-steps", type=int, default=24)
    parser.add_argument("--label-delay-steps", type=int, default=24)
    parser.add_argument("--as-of-step", type=int)
    args = parser.parse_args()
    print(monitor(
        args.model_run, args.manifest, args.output_dir, window_steps=args.window_steps,
        label_delay_steps=args.label_delay_steps, as_of_step=args.as_of_step,
    ))


if __name__ == "__main__":
    main()
