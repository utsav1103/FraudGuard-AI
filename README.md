# FraudGuard AI

FraudGuard AI detects suspicious transactions in synthetic PaySim data and tracks
how feature distributions, alerts, and model performance change over time. It
uses chronological splits, a frozen decision threshold for evaluation, and
delayed labels to simulate a monitoring and retraining workflow.

**Status:** All 10 project phases are implemented. A live PaySim event passed the
HTTP-to-Kafka smoke test on rootless Podman in WSL. The dataset is synthetic, so
metrics describe the recorded PaySim run.

## Start from a fresh clone

Use Python 3.12 and run commands from the repository root.

```bash
git clone https://github.com/utsav1103/FraudGuard-AI.git
cd FraudGuard-AI
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-lock.txt
```

1. Download and extract the [PaySim dataset](https://www.kaggle.com/datasets/ealaxi/paysim1). Save the extracted CSV as `data/raw/paysim.csv`.
2. Open JupyterLab with `python -m jupyterlab` and select the project virtual environment. Run the [feature engineering notebook](notebooks/02_feature_engineering.ipynb), then the [dataset preparation notebook](notebooks/03_data_preparation.ipynb). The [EDA notebook](notebooks/01_data_exploration.ipynb) explains the data and feature choices.
3. Train the baseline and copy the run directory printed on the last line. It contains `champion.joblib`, `run_manifest.json`, and evaluation results.

```bash
python -m src.baseline_training
```

4. Replace the example with your printed directory, then generate a monitoring report from the same model bundle.

```bash
export FRAUDGUARD_MODEL_RUN=models/baseline/YOUR_RUN_ID
python -m src.drift_monitoring --model-run "$FRAUDGUARD_MODEL_RUN"
```

5. Follow the [Podman quickstart](docs/PODMAN.md) or the [Docker Compose instructions](#phase-10--dashboard-and-local-docker-deployment) to run the dashboard and the live smoke test.

A fresh clone includes code, notebooks, and reports. The raw CSV, processed
Parquet, and fitted model bundles are generated locally. Set
`FRAUDGUARD_MODEL_RUN` explicitly to override the original run path in Compose.

## Project workflow

| Phase | Output |
|---|---|
| 1. Setup | Python 3.12 environment and pinned dependencies |
| 2. EDA | Transaction quality, fraud imbalance, and temporal patterns |
| 3. Feature engineering | Prediction-time features and sender-balance ablation |
| 4. Dataset preparation | Chronological splits, fitted preprocessors, and checksum manifests |
| 5. Baseline training | Logistic Regression and Random Forest comparison and frozen champion |
| 6. XGBoost and explainability | Cost-weighted challengers and TreeSHAP summaries |
| 7. Drift monitoring | PSI, alert volume, and performance after simulated label delays |
| 8. Retraining | Drift-triggered challenger training and promotion decision |
| 9. Serving and streaming | FastAPI scoring, Kafka replay, and invalid-event routing |
| 10. Dashboard and deployment | Streamlit monitoring, Compose services, and live smoke test |

The project uses pandas, NumPy, and PyArrow for data preparation, scikit-learn and
XGBoost for modeling, and optional MLflow tracking for retraining decisions.

## Recorded results

The original baseline benchmark selected `enhanced_random_forest_balanced`.
At its validation-selected threshold of **0.90798**, it detected **1,648 of
1,654** fraud cases in **123,580** held-out transactions, with **0 false
alerts** and **99.64% recall**. Near-perfect scores warrant caution because
PaySim's simulated fraud patterns can make sender-balance features especially
predictive. Phase 6 compares results with those features removed.

The [committed Phase 7 replay](reports/drift_monitoring/20261210T102858Z-ee2fb9b0/)
contains seven windows. Five had labels at the replay cutoff, and the feature
distributions produced 36 PSI alerts and five warnings. The files in
[`reports/model_training/`](reports/model_training/) illustrate evaluation
metrics on demonstration predictions. Your generated benchmark results are
written under `models/baseline/` and `models/xgboost/`.

The live Podman smoke test returned `"status": "passed"` for a PaySim event at
step 595, verifying that FastAPI and the Kafka worker agreed on the model
fingerprint, score, threshold, and decision.

## Exploratory Data Analysis

EDA has been completed on approximately 6.36 million synthetic financial transactions from the PaySim dataset.

| Metric | Result |
|---|---:|
| Total transactions | 6,362,620 |
| Fraudulent transactions | 8,213 |
| Fraud prevalence | 0.1291% |
| Class imbalance | 773.70:1 |
| Existing fraud rule recall | 0.1948% |
| Full balance transfer rule recall | 97.63% |

### Major Findings

- Accuracy alone is misleading due to extreme class imbalance.
- Fraudulent transactions are disproportionately represented among high-value outliers.
- TRANSFER and CASH_OUT contain all observed fraudulent transactions.
- Full balance transfer behaviour is a strong but potentially simulation-specific predictive signal.
- Receiver-side historical features are more promising than sender-side velocity features.
- Significant temporal distribution changes motivate drift monitoring.
- Post-transaction features are excluded from the initial pre-approval prediction model.

### EDA Resources

- [Exploratory Analysis Notebook](notebooks/01_data_exploration.ipynb)
- [Detailed EDA Findings](reports/eda/EDA_FINDINGS.md)
- [Dataset Summary](reports/eda/dataset_summary.json)
- [Analytical Reports](reports/eda/)
- [Exploratory Visualisations](reports/eda/figures/)

## Phase 3 — Feature Engineering

The feature engineering module generates 40 financial, account-based, temporal and historical behavioural features across 6.36 million simulated financial transactions.

### Highlights

- Strictly historical receiver transaction velocity features.
- Lifetime, 1-hour and 24-hour transaction statistics.
- Cyclical time encoding.
- Leakage-aware feature selection.
- Baseline, enhanced and sender-balance ablation configurations.
- Model-specific Scikit-learn preprocessing pipelines.
- Memory-efficient float32 model inputs.
- Compressed Parquet dataset storage.
- Automated data quality and preprocessing tests.

### Documentation

- [Feature Engineering Report](reports/feature_engineering/FEATURE_ENGINEERING.md)
- [Dataset Manifest](reports/feature_engineering/dataset_manifest.json)
- [Final Feature Quality Report](reports/feature_engineering/final_feature_quality.csv)
- [Model Feature Sets](reports/feature_engineering/model_feature_sets.json)

## Phase 4 — Dataset Preparation

**Status: Completed after final verification**

Implemented a chronological, reproducible and leakage-aware dataset preparation pipeline for 6.36 million PaySim transactions.

### Key achievements

- Chronological 60/20/20 elapsed-time splitting.
- Baseline, enhanced and sender-balance ablation feature configurations.
- Training-only class weighting and preprocessing.
- Algorithm-specific preprocessing for Logistic Regression, Random Forest and XGBoost.
- Exact predictor and chronological integrity validation.
- 27 validated preprocessing combinations.
- Nine serialized preprocessing pipelines.
- SHA-256 dataset and artifact verification.
- Reproducible experiment and environment manifests.
- 310 passing automated tests at the artifact preparation checkpoint.

### Dataset partitions

| Partition | Transactions | Fraud Cases |
|---|---:|---:|
| Training | 6,010,937 | 5,007 |
| Validation | 228,103 | 1,552 |
| Testing | 123,580 | 1,654 |

### Documentation

- [Dataset Preparation Report](reports/dataset_preparation/DATASET_PREPARATION.md)
- [Experiment Manifest](reports/dataset_preparation/experiment_manifest.json)
- [Leakage Audit](reports/dataset_preparation/leakage_audit_report.csv)
- [Predictor Integrity Report](reports/dataset_preparation/predictor_integrity_report.csv)
- [Preprocessing Artifact Report](reports/dataset_preparation/preprocessing_artifact_report.csv)
- [Residual Risk Register](reports/dataset_preparation/residual_risk_register.csv)
- [Dataset Preparation Notebook](notebooks/03_data_preparation.ipynb)

### Reproducing the artifacts

Create the project environment using the recorded dependencies, obtain the PaySim dataset, and execute the feature engineering and dataset preparation notebooks in order.

Generated datasets and fitted binary artifacts are intentionally excluded from version control.

## Phase 5 — Baseline Model Training

Run Phase 3 and Phase 4 first to generate the engineered PaySim Parquet file and the
fitted preprocessing artifacts listed in the experiment manifest. Then run from the
repository root in the project environment:

```bash
python -m src.baseline_training
```

You can also run the [training notebook](notebooks/04_baseline_model_training.ipynb).
The training job compares a dummy prior with weighted and unweighted Logistic
Regression and Random Forest across the three prepared feature sets.

The job ranks the trained classifiers by validation average precision and picks
the alert threshold by validation F1. It evaluates only the chosen classifier on
the chronological test partition. Each completed run writes a validation comparison
CSV, test metrics, a run manifest, and a fitted champion bundle under
`models/baseline/`. The bundle includes the preprocessor, ordered input features,
classifier, and threshold. Load joblib artifacts only from trusted runs.

The full PaySim training results are generated locally. Use the resulting metrics
and alert rate to establish the baseline for cost-sensitive XGBoost.

## Phase 6 — Cost-sensitive XGBoost and explainability

Use the completed Phase 5 run directory and the same Phase 4 dataset, manifest,
and fitted preprocessors. Run from the repository root in the project environment:

```bash
python -m src.xgboost_training --baseline-run models/baseline/YOUR_PHASE_5_RUN
```

The command verifies the dataset and baseline model fingerprints. It trains
four XGBoost models using the enhanced and sender-balance ablation feature sets,
each with and without positive-class weighting. Weighting uses the training
partition's negative-to-positive count ratio. The default uses CPU histogram
training with 150 trees and two workers. Keep tree and worker settings fixed
when reproducing a run.

The job selects the XGBoost challenger by validation average precision and
sets each candidate's alert threshold by validation F1. Only the selected
challenger and the frozen Phase 5 baseline are scored on the test partition.
The run saves the challenger without changing the Phase 5 model.

Each completed run under `models/xgboost/` includes:

| Output | Contents |
| --- | --- |
| `validation_comparison.csv` | Compare the frozen baseline and four XGBoost candidates, including alert counts, missed frauds, and false alerts. |
| `test_comparison.json` | Baseline and selected challenger evaluated on the same held-out split at their validation-selected thresholds. |
| `*_shap_importance.csv` | Mean absolute TreeSHAP values for each XGBoost candidate. |
| `*_shap_predictions.csv` | Per-feature contributions for up to 512 sampled validation rows, alongside fraud scores, labels, and raw margins. Row positions refer to the validation partition. Contributions and the bias sum to the margin in log-odds. |
| `challenger.joblib` and `run_manifest.json` | The selected XGBoost bundle and its training parameters, threshold, features, and artifact fingerprints. |

Compare the weighted enhanced and ablation rows to measure how much validation
performance depends on sender-balance inputs. Use the SHAP files to identify
which inputs contributed to individual scores and verify feature availability
before transaction approval. These scores measure performance on simulated
PaySim data.

## Phase 7 — Drift and model performance monitoring

Replay the Phase 4 test period with your frozen Phase 5 champion or Phase 6
challenger. Pass the directory containing its run manifest and fitted model:

```bash
python -m src.drift_monitoring --model-run models/baseline/YOUR_PHASE_5_RUN
# To monitor XGBoost, pass models/xgboost/YOUR_PHASE_6_RUN instead.
```

The monitor verifies the model and dataset fingerprints. It uses validation as a
fixed reference and measures population stability index (PSI) on raw model inputs
and fraud scores. Numeric bins use reference quantiles with explicit missing and
tail buckets. Categorical profiles track categories seen during validation,
unknown values, and missing values.

The defaults replay 24 PaySim steps per window and release labels 24 steps after
the window closes. Every observed window reports score drift and alert volume
immediately. Label-dependent metrics appear only once the simulated labels are
available. Use `--as-of-step` to reproduce an earlier view or advance beyond the test
period to release the final labels. For the published PaySim split, use
`--as-of-step 767` to release all labels with the default delay. Use
`--window-steps` and `--label-delay-steps` to change the replay settings.

| Output under `reports/drift_monitoring/` | Contents |
| --- | --- |
| `windows.csv` | Chronological windows, label availability, fraud alert rates, score PSI, and labeled performance. |
| `feature_drift.csv` | Feature and score PSI per window. |
| `alerts.csv` | Completed-window drift warnings at PSI ≥ 0.10, alerts at PSI ≥ 0.25, and recall drops of at least 10 percentage points from validation. |
| `reference.json` and `run_manifest.json` | Reference bins, metrics, fingerprints, thresholds, and replay settings. |

PSI requires at least 100 rows in both the reference and the current window.
Recall alerts require at least 10 fraud labels in a window. These thresholds
are monitoring defaults for the PaySim replay. A drift alert identifies a
distribution change to investigate.

## Phase 8 — Drift-triggered retraining and champion–challenger evaluation

Generate a Phase 7 report from the model you intend to evaluate, and pass both
directories below. The retraining command checks the dataset, Phase 4 manifest,
and model fingerprints. Use the committed monitoring snapshot to inspect the
original replay, and generate a fresh snapshot for a newly trained bundle.

```bash
python -m src.retraining \
  --monitor-run reports/drift_monitoring/YOUR_PHASE_7_RUN \
  --model-run models/baseline/YOUR_PHASE_5_RUN
```

The replay uses the first severe alert from a completed window. It trains a fresh
cost-weighted XGBoost model on up to 168 recent steps ending at the trigger,
starting no earlier than the original validation period. Its preprocessor is fitted
on that training period. The next 24 steps calibrate the alert threshold by F1.
The challenger is available once those calibration labels mature. The following
48 steps after that point form the holdout. Promotion waits until the entire
holdout's labels are available and it contains at least 20 examples of each class.

The gate compares the champion and challenger on identical holdout rows at their
own frozen thresholds. A challenger must have no additional missed frauds or false
alerts, keep average precision within 0.0001 of the champion or better, and either
reduce an error count or improve average precision by at least 0.0001.

Each run writes `decision.json` and `selected_model.json` under
`models/retraining/`. When training runs, it also saves `challenger.joblib`.
The selection file identifies the model for this replay decision. The existing
champion artifact is kept so it remains available. The command records why it
retained the champion if no alert qualifies, the holdout is unavailable, or the
candidate fails the gate. Use `--as-of-step` to advance beyond a monitoring snapshot
and allow more labels to mature. Use `--calibration-steps`, `--evaluation-steps`,
or `--train-steps` to set replay lengths before evaluating outcomes.

To record runs and metrics in a local MLflow database, install `mlflow` in the
project environment and add `--mlflow-dir models/retraining/mlflow` to the
command. Tracking records the decision, selected model metadata, and comparison
metrics. Phase 8 is a retrospective PaySim replay, so its holdout results describe
the replay period.

### Continue a retraining cycle

Use the newest Phase 8 run directory as `--model-run` for the next monitoring
and retraining commands. Both commands read `selected_model.json` when you pass a
Phase 8 run. The next retraining command uses that run's decision as its history.
If you pass the original Phase 5 or Phase 6 directory instead, pass the latest
Phase 8 decision directory explicitly with `--previous-run`.

```bash
cycle_run="models/retraining/YOUR_PHASE_8_RUN"
python -m src.drift_monitoring --model-run "$cycle_run"

# Substitute the path printed by the monitoring command.
python -m src.retraining \
  --monitor-run reports/drift_monitoring/YOUR_NEW_MONITORING_RUN \
  --model-run "$cycle_run"
```

For a pending decision, rerun with its Phase 8 directory and advance
`--as-of-step` to release the required labels. The original plan is carried
forward. When a challenger was already fitted, its exact saved bundle is verified
and reused. Once a decision finishes, the next cycle considers alerts from windows
that start after that decision's cutoff. Retain the latest decision directory to
carry that cutoff forward.

After promotion, the labeled evaluation period becomes the new model's drift
reference. Monitoring starts after the promotion cutoff. PaySim ends at step 743,
so a promotion near that boundary can leave few or no windows for another cycle.

## Phase 9 — FastAPI inference and Kafka replay

In the existing project environment, install the serving dependencies and point
the API at a Phase 5 or 6 model run or a Phase 8 selection directory:

```bash
python -m pip install -r requirements-serving.txt
export FRAUDGUARD_MODEL_RUN=models/retraining/YOUR_PHASE_8_RUN
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000/docs` for the API. `GET /health` reports readiness
after the verified model bundle is loaded. `GET /model` returns its name,
fingerprint, threshold and ordered feature contract. `POST /predict` accepts a
transaction ID, an optional PaySim step, and the engineered features listed
by `GET /model`. The response includes a fraud score, the decision at the
frozen threshold, and the model fingerprint. Kafka uses the same payload and
scoring code. Provide engineered features using the training definitions,
including the historical features. The service does not derive account history
from a single request. Scores from weighted classifiers are decision scores and
may require calibration before interpreting them as fraud probabilities.

In another terminal with the project environment active, send one recorded event
to the API. Set `model_run` to the same directory the API is serving:

```bash
model_run=models/retraining/YOUR_PHASE_8_RUN
python -c 'import json, sys; from streaming.replay import replay_events; print(json.dumps(next(replay_events(sys.argv[1]))))' "$model_run" |
  curl --fail-with-body -sS http://127.0.0.1:8000/predict \
    -H 'Content-Type: application/json' --data-binary @-
```

To run the Kafka demo, start a broker on `localhost:9092`. If you have Docker,
you can start a local Apache Kafka broker with:

```bash
docker run --rm --name fraudguard-kafka -p 127.0.0.1:9092:9092 apache/kafka:4.4.0
```

Once the broker is ready, start the worker in one project terminal and the
replay in another. Set `model_run` in both terminals:

```bash
python -m streaming.score --model-run "$model_run"
python -m streaming.replay --model-run "$model_run" --limit 20
```

Kafka sends PaySim transactions in chronological order on the replay partition.
The replay leaves labels out of the input records. Valid results go to
`fraudguard.predictions`. Invalid requests go to `fraudguard.invalid` with the
source offset and reason. The worker commits the input offset after Kafka
acknowledges the output. A restart between delivery and commit can repeat a
prediction, so downstream consumers can deduplicate by transaction ID and
model fingerprint. Use separate topics for replays with different feature
contracts. On a broker with topic auto-creation disabled, create
`fraudguard.transactions`, `fraudguard.predictions`, and `fraudguard.invalid`
before starting the worker.

A promoted Phase 8 model replays only steps after its promotion cutoff. If no
test steps remain, use the Phase 5 run for the PaySim demo and set both the API
and worker to that same run.

## Phase 10 — Dashboard and local Docker deployment

Use the [Podman instructions](docs/PODMAN.md) on WSL without Docker Desktop.
For Docker, start your Docker engine. From the repository root, set the Phase 5
model run path printed by your training command. Stop any existing
Uvicorn process using port 8000, or set `FRAUDGUARD_API_PORT=8001` before starting
Compose.

```bash
export FRAUDGUARD_MODEL_RUN=models/baseline/YOUR_RUN_ID
docker compose up --build -d --wait
docker compose run --rm smoke
```

Open [the dashboard](http://127.0.0.1:8501) and the API docs at
`http://127.0.0.1:${FRAUDGUARD_API_PORT:-8000}/docs` using your configured port.
The dashboard shows recorded drift and labeled performance, recent Kafka
predictions, and a form for scoring an engineered transaction through the API.
The smoke command checks dashboard readiness, scores the same PaySim event via
HTTP and Kafka, and confirms matching model fingerprints, scores, and decisions.

To populate the dashboard with a short replay:

```bash
docker compose run --rm replay --limit 20
```

Select **Kafka predictions** and click **Refresh Kafka predictions**. The dashboard
reads a bounded snapshot and does not advance the worker's offsets. To inspect
the running stack or stop it:

```bash
docker compose ps
docker compose logs --tail=60 api worker dashboard
docker compose down
```

Compose mounts the existing prepared data, model artifacts, and reports
read-only. Kafka retains messages and worker offsets in a named volume. Keep
`FRAUDGUARD_MODEL_RUN` relative to the repository root and under `models/`.
To serve your latest Phase 8 decision, point it at that run directory. Use a
Phase 8 selection with a relative bundle path for the mounted workspace.
If that decision leaves no remaining PaySim rows, use the Phase 5 baseline for
the Kafka replay and smoke test.

To run the dashboard alongside the standalone Phase 9 services without Docker:

```bash
python -m pip install -r requirements-serving.txt -r requirements-dashboard.txt
python -m streamlit run dashboard/app.py --server.address=127.0.0.1
```

For automated verification with the project and dashboard dependencies
installed, run `python -m pytest -q`. The dashboard tests cover the committed
monitoring snapshot and exercise HTTP-to-Kafka scoring against a local mock
broker. The Compose smoke command verifies the deployed services with local
PaySim artifacts. Without the raw CSV, exclude the test that reads it with
`python -m pytest -q -k 'not test_load_sample_dataset'`.
