# Run FraudGuard AI with rootless Podman on WSL

Run these commands in Ubuntu under WSL as your regular user. First complete the
[artifact setup](../README.md#start-from-a-fresh-clone) and set
`FRAUDGUARD_MODEL_RUN` to the baseline directory printed by training.

```bash
sudo apt update
sudo apt install -y podman podman-compose acl

cd ~/projects/FraudGuard-AI
export FRAUDGUARD_MODEL_RUN=models/baseline/YOUR_RUN_ID
export FRAUDGUARD_API_PORT=8001
```

Port 8001 leaves port 8000 available for a standalone Uvicorn session.
Use a model path relative to the repo root so it resolves inside the container.

## Allow the container to read the generated files

The image runs as UID 65534. A model run created by a temporary directory can be
private to your WSL account. For the default rootless UID mapping, grant the
container user access to the selected baseline, dataset manifest, and Parquet.
Run this from the repo root **before starting Compose**.

```bash
container_uid=$(podman unshare cat /proc/self/uid_map |
  awk '$1 <= 65534 && 65534 < $1 + $3 { print $2 + 65534 - $1 }')

test -n "$container_uid" &&
setfacl -m "u:$container_uid:--x"   models models/baseline "$FRAUDGUARD_MODEL_RUN" data/processed reports reports/dataset_preparation &&
setfacl -m "u:$container_uid:r--"   "$FRAUDGUARD_MODEL_RUN/run_manifest.json" "$FRAUDGUARD_MODEL_RUN/champion.joblib"   data/processed/paysim_features.parquet reports/dataset_preparation/experiment_manifest.json &&
setfacl -R -m "u:$container_uid:r-X" reports/drift_monitoring
```

## Build, start, and test

```bash
podman pull docker.io/library/python:3.12-slim
podman pull docker.io/apache/kafka:4.4.0

podman build --tag fraudguard-local . &&
podman-compose -f compose.yaml up -d --no-build
```

```bash
curl -fsS --retry 5 --retry-connrefused --retry-delay 2 http://127.0.0.1:8001/health &&
curl -fsS --retry 5 --retry-connrefused --retry-delay 2 http://127.0.0.1:8501/_stcore/health &&
podman-compose -f compose.yaml --profile tools run --rm --no-deps smoke
```

The smoke test reports `"status": "passed"` when the API and Kafka agree on a
PaySim prediction. Open [the dashboard](http://127.0.0.1:8501) or [the API docs](http://127.0.0.1:8001/docs).
Publish a small batch with:

```bash
podman-compose -f compose.yaml --profile tools run --rm --no-deps replay --limit 20
```

In Streamlit, choose **Kafka predictions** and click **Refresh Kafka predictions**.

## Diagnose startup

If Compose appears stuck, interrupt it and inspect the existing containers:

```bash
podman ps -a --filter name=fraudguard-ai
podman logs --tail=40 fraudguard-ai_api_1
podman logs --tail=40 fraudguard-ai_kafka-init_1
```

If the API reports `PermissionError`, check the selected model path and apply
the ACLs above. If Kafka is healthy, Kafka init exited with code 0, and the
worker and dashboard were already created, resume without rebuilding:

```bash
podman start fraudguard-ai_api_1
curl -fsS --retry 5 --retry-connrefused --retry-delay 2 http://127.0.0.1:8001/health &&
podman start fraudguard-ai_worker_1 fraudguard-ai_dashboard_1
```

Run the smoke check again after both health endpoints respond. Use
`podman-compose -f compose.yaml down` to stop the stack.
