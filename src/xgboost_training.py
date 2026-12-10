"""Train Phase 6 XGBoost challengers and explain their validation predictions."""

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
from xgboost import DMatrix, XGBClassifier, __version__ as xgboost_version

from configs.settings import (
    EXPERIMENT_MANIFEST_PATH,
    MODELS_DIR,
    PROJECT_ROOT,
    RANDOM_STATE,
    SENDER_BALANCE_FEATURES,
)
from src.artifact_manager import (
    calculate_file_checksum,
    load_json_artifact,
    load_preprocessing_artifact,
    save_json_artifact,
    verify_file_checksum,
)
from src.baseline_training import evaluate, load_split, select_threshold

logger = logging.getLogger(__name__)
CONFIGURATIONS = ("enhanced", "ablation")
MAX_SHAP_ROWS = 512


def explain_validation(model, preprocessor, matrix, labels, probabilities, threshold):
    """Explain a reproducible validation sample on the raw log-odds scale."""
    rng = np.random.default_rng(RANDOM_STATE)
    positions = np.sort(rng.choice(len(labels), min(len(labels), MAX_SHAP_ROWS), replace=False))
    booster = model.get_booster()
    sample = DMatrix(matrix[positions], nthread=model.n_jobs)
    values = booster.predict(sample, pred_contribs=True)
    margins = booster.predict(sample, output_margin=True)
    np.testing.assert_allclose(values.sum(axis=1), margins, rtol=1e-4, atol=1e-4)

    names = preprocessor.get_feature_names_out()
    contributions = pd.DataFrame(values[:, :-1], columns=names)
    importance = (
        contributions.abs().mean().rename("mean_abs_shap")
        .rename_axis("feature").reset_index()
        .sort_values("mean_abs_shap", ascending=False, kind="stable")
    )
    contributions.insert(0, "validation_position", positions)
    contributions.insert(1, "label", np.asarray(labels)[positions])
    contributions.insert(2, "fraud_score", probabilities[positions])
    contributions.insert(3, "alert", probabilities[positions] >= threshold)
    contributions.insert(4, "bias_log_odds", values[:, -1])
    contributions.insert(5, "margin_log_odds", margins)
    return importance, contributions


def score_bundle(bundle, model_type, experiment, dataset_path, partition):
    matrix, labels = load_split(
        experiment, dataset_path, bundle["features"], bundle["preprocessor"], model_type, partition,
    )
    return evaluate(labels, bundle["model"].predict_proba(matrix)[:, 1], bundle["threshold"])


def train_xgboost(
    baseline_run, manifest_path=EXPERIMENT_MANIFEST_PATH, output_dir=MODELS_DIR / "xgboost",
    *, trees=150, jobs=2,
):
    """Compare four challengers and publish one complete, reproducible run."""
    if trees < 1 or jobs < 1:
        raise ValueError("trees and jobs must be positive.")

    experiment = load_json_artifact(manifest_path)
    dataset = experiment["dataset"]["processed_dataset"]
    dataset_path = PROJECT_ROOT / dataset["path"]
    manifest_sha256 = calculate_file_checksum(manifest_path)
    baseline_run = Path(baseline_run)
    baseline_manifest = load_json_artifact(baseline_run / "run_manifest.json")
    if (baseline_manifest["dataset_sha256"] != dataset["sha256"]
            or baseline_manifest["phase4_manifest_sha256"] != manifest_sha256):
        raise ValueError("Phase 5 and Phase 6 must use the same Phase 4 dataset and manifest.")

    feature_sets = experiment["feature_configurations"]
    expected_ablation = [
        feature for feature in feature_sets["enhanced"] if feature not in SENDER_BALANCE_FEATURES
    ]
    if feature_sets["ablation"] != expected_ablation or expected_ablation == feature_sets["enhanced"]:
        raise ValueError("The ablation must remove exactly the configured sender-balance features.")

    verify_file_checksum(dataset_path, dataset["sha256"])
    baseline_path = baseline_run / "champion.joblib"
    verify_file_checksum(baseline_path, baseline_manifest["champion_sha256"])
    baseline = joblib.load(baseline_path)
    baseline_type = baseline_manifest["preprocessing"]["model_type"]
    baseline_validation = score_bundle(baseline, baseline_type, experiment, dataset_path, "validation")
    results = [{
        "candidate": baseline_manifest["champion"],
        "configuration": baseline_manifest["preprocessing"]["configuration"],
        "model_type": baseline_type,
        **baseline_validation,
    }]
    params = {
        "objective": "binary:logistic",
        "tree_method": "hist",
        "n_estimators": trees,
        "max_depth": 5,
        "learning_rate": 0.1,
        "max_bin": 128,
        "n_jobs": jobs,
        "random_state": RANDOM_STATE,
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    run_dir = output_dir / run_id
    winner = None

    with TemporaryDirectory(prefix=".training-", dir=output_dir) as staging:
        workspace = Path(staging)
        challenger_path = workspace / "challenger.joblib"
        for configuration in CONFIGURATIONS:
            features = feature_sets[configuration]
            preprocessor_metadata = experiment["preprocessing_configurations"][f"{configuration}_xgboost"]
            preprocessor = load_preprocessing_artifact(
                PROJECT_ROOT / preprocessor_metadata["artifact_path"], preprocessor_metadata["sha256"],
            )
            X_train, y_train = load_split(experiment, dataset_path, features, preprocessor, "xgboost", "train")
            X_val, y_val = load_split(experiment, dataset_path, features, preprocessor, "xgboost", "validation")
            positives = int(y_train.sum())
            class_ratio = (len(y_train) - positives) / positives

            for weighting, weight in (("unweighted", 1.0), ("weighted", class_ratio)):
                name = f"{configuration}_xgboost_{weighting}"
                logger.info("Training %s on %s rows", name, len(y_train))
                model = XGBClassifier(**params, scale_pos_weight=weight)
                started = perf_counter()
                model.fit(X_train, y_train)
                fit_seconds = perf_counter() - started
                probabilities = model.predict_proba(X_val)[:, 1]
                threshold = select_threshold(y_val, probabilities)
                metrics = evaluate(y_val, probabilities, threshold)
                result = {
                    "candidate": name, "configuration": configuration, "model_type": "xgboost",
                    "weighting": weighting, "scale_pos_weight": weight, "fit_seconds": fit_seconds,
                    **metrics,
                }
                results.append(result)
                importance, contributions = explain_validation(
                    model, preprocessor, X_val, y_val, probabilities, threshold,
                )
                importance.to_csv(workspace / f"{name}_shap_importance.csv", index=False)
                contributions.to_csv(workspace / f"{name}_shap_predictions.csv", index=False)

                if winner is None or metrics["average_precision"] > winner["average_precision"]:
                    winner = result
                    joblib.dump(
                        {"model": model, "preprocessor": preprocessor, "features": features,
                         "threshold": threshold},
                        challenger_path, compress=3,
                    )
            del X_train, y_train, X_val, y_val

        pd.DataFrame(results).to_csv(workspace / "validation_comparison.csv", index=False)
        challenger = joblib.load(challenger_path)
        challenger_test = score_bundle(challenger, "xgboost", experiment, dataset_path, "test")
        baseline_test = score_bundle(baseline, baseline_type, experiment, dataset_path, "test")
        save_json_artifact(
            {"baseline": baseline_test, "challenger": challenger_test}, workspace / "test_comparison.json",
        )
        save_json_artifact(
            {
                "baseline": baseline_manifest["champion"],
                "baseline_sha256": baseline_manifest["champion_sha256"],
                "challenger": winner["candidate"],
                "challenger_sha256": calculate_file_checksum(challenger_path),
                "challenger_features": challenger["features"],
                "challenger_threshold": challenger["threshold"],
                "xgboost_version": xgboost_version,
                "model_parameters": {**params, "scale_pos_weight": winner["scale_pos_weight"]},
                "selection_metric": "validation_average_precision",
                "threshold_policy": "maximum_validation_f1",
                "dataset_sha256": dataset["sha256"],
                "phase4_manifest_sha256": manifest_sha256,
                "preprocessing": experiment["preprocessing_configurations"][
                    f"{winner['configuration']}_xgboost"
                ],
                "shap": {"split": "validation", "scale": "log_odds", "max_rows": MAX_SHAP_ROWS,
                         "random_state": RANDOM_STATE},
            },
            workspace / "run_manifest.json",
        )
        workspace.rename(run_dir)
    return run_dir


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=EXPERIMENT_MANIFEST_PATH)
    parser.add_argument("--output-dir", type=Path, default=MODELS_DIR / "xgboost")
    parser.add_argument("--trees", type=int, default=150)
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    print(train_xgboost(args.baseline_run, args.manifest, args.output_dir, trees=args.trees, jobs=args.jobs))


if __name__ == "__main__":
    main()
