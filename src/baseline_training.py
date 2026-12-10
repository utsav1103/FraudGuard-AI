"""Train and compare fraud classifiers on the prepared chronological splits."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
)

from configs.settings import EXPERIMENT_MANIFEST_PATH, MODELS_DIR, PROJECT_ROOT, RANDOM_STATE
from src.artifact_manager import (
    calculate_file_checksum,
    load_json_artifact,
    load_preprocessing_artifact,
    save_json_artifact,
    verify_file_checksum,
)
from src.model_dataset import prepare_model_partition
from src.training_preprocessing import transform_model_partition

logger = logging.getLogger(__name__)


def select_threshold(labels, probabilities):
    """Maximize validation F1, breaking ties in favor of fewer alerts."""
    precision, recall, thresholds = precision_recall_curve(labels, probabilities)
    total = precision[:-1] + recall[:-1]
    f1 = np.divide(
        2 * precision[:-1] * recall[:-1], total,
        out=np.zeros_like(total), where=total > 0,
    )
    return float(thresholds[np.flatnonzero(f1 == f1.max())[-1]])


def evaluate(labels, probabilities, threshold):
    predictions = probabilities >= threshold
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "rows": len(labels),
        "fraud_prevalence": float(np.mean(labels)),
        "average_precision": float(average_precision_score(labels, probabilities)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "threshold": threshold,
        "precision": float(tp / max(tp + fp, 1)),
        "recall": float(tp / (tp + fn)),
        "f1": float(2 * tp / (2 * tp + fp + fn)),
        "alert_count": int(tp + fp),
        "alert_rate": float(np.mean(predictions)),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
    }


def load_split(manifest, dataset_path, features, preprocessor, model_type, split):
    inputs, labels = prepare_model_partition(features, split, file_path=dataset_path)
    expected = manifest["splits"][split]
    if len(labels) != expected["rows"] or int(labels.sum()) != expected["fraud_count"]:
        raise ValueError(f"{split} partition differs from the experiment manifest.")
    return transform_model_partition(preprocessor, inputs, model_type), labels


def train_baselines(manifest_path=EXPERIMENT_MANIFEST_PATH, output_dir=MODELS_DIR / "baseline"):
    """Publish one run after all validation experiments and the final test finish."""
    manifest_path = Path(manifest_path)
    manifest = load_json_artifact(manifest_path)
    dataset = manifest["dataset"]["processed_dataset"]
    dataset_path = PROJECT_ROOT / dataset["path"]
    verify_file_checksum(dataset_path, dataset["sha256"])

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_dir = output_dir / run_id
    results = []
    winner = None

    with TemporaryDirectory(prefix=".training-", dir=output_dir) as staging:
        workspace = Path(staging)
        for configuration, features in manifest["feature_configurations"].items():
            for model_type in ("logistic", "random_forest"):
                metadata = manifest["preprocessing_configurations"][f"{configuration}_{model_type}"]
                preprocessor = load_preprocessing_artifact(
                    PROJECT_ROOT / metadata["artifact_path"], metadata["sha256"],
                )
                X_train, y_train = load_split(
                    manifest, dataset_path, features, preprocessor, model_type, "train",
                )
                X_val, y_val = load_split(
                    manifest, dataset_path, features, preprocessor, model_type, "validation",
                )
                candidates = {}
                if configuration == "baseline" and model_type == "logistic":
                    candidates["dummy_baseline"] = DummyClassifier(strategy="prior")
                for weighting, class_weight in (("unweighted", None), ("balanced", "balanced")):
                    if model_type == "logistic":
                        model = LogisticRegression(
                            max_iter=500, class_weight=class_weight, random_state=RANDOM_STATE,
                        )
                    else:
                        model = RandomForestClassifier(
                            max_depth=12, min_samples_leaf=20, n_estimators=50, n_jobs=2,
                            class_weight=class_weight, random_state=RANDOM_STATE,
                        )
                    candidates[f"{configuration}_{model_type}_{weighting}"] = model

                for name, model in candidates.items():
                    logger.info("Training %s on %s rows", name, len(y_train))
                    started = perf_counter()
                    model.fit(X_train, y_train)
                    fit_seconds = perf_counter() - started
                    probabilities = model.predict_proba(X_val)[:, 1]
                    threshold = select_threshold(y_val, probabilities)
                    metrics = evaluate(y_val, probabilities, threshold)
                    result = {
                        "experiment": name, "configuration": configuration,
                        "model_type": model_type, "fit_seconds": fit_seconds, **metrics,
                    }
                    results.append(result)
                    if name != "dummy_baseline" and (
                        winner is None or metrics["average_precision"] > winner["average_precision"]
                    ):
                        winner = result
                        joblib.dump(
                            {"model": model, "preprocessor": preprocessor,
                             "features": features, "threshold": threshold},
                            workspace / "champion.joblib", compress=3,
                        )
                del X_train, y_train, X_val, y_val

        bundle = joblib.load(workspace / "champion.joblib")
        X_test, y_test = load_split(
            manifest, dataset_path, bundle["features"], bundle["preprocessor"],
            winner["model_type"], "test",
        )
        test_metrics = evaluate(
            y_test, bundle["model"].predict_proba(X_test)[:, 1], bundle["threshold"],
        )
        pd.DataFrame(results).sort_values(
            "average_precision", ascending=False, kind="stable",
        ).to_csv(workspace / "validation_comparison.csv", index=False)
        save_json_artifact(test_metrics, workspace / "test_metrics.json")
        save_json_artifact(
            {
                "selection_metric": "validation_average_precision",
                "threshold_policy": "maximum_validation_f1",
                "champion": winner["experiment"],
                "champion_threshold": bundle["threshold"],
                "features": bundle["features"],
                "preprocessing": manifest["preprocessing_configurations"][
                    f"{winner['configuration']}_{winner['model_type']}"
                ],
                "dataset_sha256": dataset["sha256"],
                "phase4_manifest_sha256": calculate_file_checksum(manifest_path),
                "champion_sha256": calculate_file_checksum(workspace / "champion.joblib"),
                "random_state": RANDOM_STATE,
                "experiments": len(results),
            },
            workspace / "run_manifest.json",
        )
        workspace.rename(run_dir)

    return run_dir


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=EXPERIMENT_MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=MODELS_DIR / "baseline")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(train_baselines(args.manifest, args.output_dir))


if __name__ == "__main__":
    main()
