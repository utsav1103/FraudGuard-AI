"""Check HTTP and Kafka scoring parity in the deployed stack."""

import json
import math
import os
from time import monotonic
from uuid import uuid4

from confluent_kafka import KafkaException, Producer
import httpx

from dashboard.kafka_snapshot import open_snapshot
from streaming.kafka_io import JsonPublisher
from streaming.replay import replay_events


def run_smoke(model_run, api_url, dashboard_url, bootstrap, *, event=None, timeout=30):
    with httpx.Client(timeout=5, trust_env=False) as client:
        health = client.get(f"{api_url}/health")
        health.raise_for_status()
        if health.json() != {"status": "ready"}:
            raise RuntimeError("The fraud API did not report readiness.")
        client.get(f"{dashboard_url}/_stcore/health").raise_for_status()
        if event is None:
            event = next(replay_events(model_run), None)
        if event is None:
            raise RuntimeError("No replayable rows remain. Use the Phase 5 model for the smoke test.")

        transaction_id = f"smoke-{uuid4().hex}"
        event = {**event, "transaction_id": transaction_id}
        response = client.post(f"{api_url}/predict", json=event)
        response.raise_for_status()
        expected = response.json()

    consumer, _ = open_snapshot(bootstrap, "fraudguard.predictions")
    try:
        publisher = JsonPublisher(Producer({
            "bootstrap.servers": bootstrap, "enable.idempotence": True, "message.timeout.ms": 25000,
        }))
        publisher.enqueue("fraudguard.transactions", "paysim", event)
        publisher.flush()
        deadline = monotonic() + timeout
        while monotonic() < deadline:
            message = consumer.poll(0.25)
            if message is None:
                continue
            if message.error():
                raise KafkaException(message.error())
            result = json.loads(message.value())
            if result["transaction_id"] != transaction_id:
                continue
            for field in ("step", "threshold", "alert", "model_sha256"):
                if result[field] != expected[field]:
                    raise RuntimeError(f"API and Kafka differ on {field}.")
            if not math.isclose(result["fraud_score"], expected["fraud_score"], rel_tol=1e-9, abs_tol=1e-12):
                raise RuntimeError("API and Kafka returned different fraud scores.")
            return result
        raise RuntimeError("No matching Kafka prediction was received before the timeout.")
    finally:
        consumer.close()


def main():
    result = run_smoke(
        os.environ["FRAUDGUARD_MODEL_RUN"],
        os.environ.get("FRAUDGUARD_API_URL", "http://127.0.0.1:8000"),
        os.environ.get("FRAUDGUARD_DASHBOARD_URL", "http://127.0.0.1:8501"),
        os.environ.get("FRAUDGUARD_KAFKA_SERVERS", "localhost:9092"),
    )
    print(json.dumps({"status": "passed", "prediction": result}, indent=2))


if __name__ == "__main__":
    main()
