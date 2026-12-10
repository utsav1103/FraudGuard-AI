import json
from time import monotonic

import joblib
import pandas as pd
import pytest
from confluent_kafka import Consumer, Producer
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from api.main import create_app
from src.artifact_manager import calculate_file_checksum
from src.inference import Scorer
from src.training_preprocessing import fit_training_preprocessor
from streaming import replay
from streaming.kafka_io import JsonPublisher
from streaming.score import process_message


@pytest.fixture
def model_and_data(tmp_path, monkeypatch):
    monkeypatch.setattr(replay, "PROJECT_ROOT", tmp_path)
    features = ["type", "amount", "full_balance_transfer"]
    frame = pd.DataFrame({
        "step": [594, 594, 596, 595, 595],
        "type": ["PAYMENT", "TRANSFER", "TRANSFER", "PAYMENT", "TRANSFER"],
        "amount": [5., 1000., 2000., 6., 1500.],
        "full_balance_transfer": [0, 1, 1, 0, 1],
        "isFraud": [0, 1, 1, 0, 1],
    })
    dataset = tmp_path / "features.parquet"
    frame.to_parquet(dataset)
    dataset_hash = calculate_file_checksum(dataset)
    manifest = tmp_path / "phase4.json"
    manifest.write_text(json.dumps({
        "dataset": {"processed_dataset": {"path": dataset.name, "sha256": dataset_hash}},
        "splits": {"test": {"start_step": 595, "end_step": 596}},
    }))
    train = frame[frame["step"] == 594]
    preprocessor, matrix, _ = fit_training_preprocessor(train[features], features, "logistic")
    model = LogisticRegression().fit(matrix, train["isFraud"])
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    bundle = baseline / "champion.joblib"
    joblib.dump({"model": model, "preprocessor": preprocessor, "features": features, "threshold": 0.5}, bundle)
    checksum = calculate_file_checksum(bundle)
    decision = tmp_path / "phase8"
    decision.mkdir()
    (decision / "decision.json").write_text(json.dumps({
        "status": "retain_champion", "champion": "synthetic_champion", "champion_sha256": checksum,
        "dataset_sha256": dataset_hash, "phase4_manifest_sha256": calculate_file_checksum(manifest),
    }))
    (decision / "selected_model.json").write_text(json.dumps({
        "role": "incumbent", "model_path": "../baseline/champion.joblib", "sha256": checksum,
        "model_type": "logistic",
    }))
    return decision, manifest


def test_api_uses_phase8_selection_and_validates_inputs(model_and_data):
    run, manifest = model_and_data
    event = next(replay.replay_events(run, manifest))
    with TestClient(create_app(run)) as client:
        assert client.get("/health").json()["status"] == "ready"
        assert client.get("/model").json()["features"] == ["type", "amount", "full_balance_transfer"]
        response = client.post("/predict", json=event)
        assert response.status_code == 200
        assert response.json()["transaction_id"] == event["transaction_id"]
        assert response.json()["alert"] is False
        for update in ({"isFraud": 0}, {"type": "UNKNOWN"}, {"amount": "5"}, {"full_balance_transfer": None}):
            invalid = dict(event, features={**event["features"], **update})
            assert client.post("/predict", json=invalid).status_code == 422
        missing = dict(event, features={"type": "PAYMENT"})
        assert client.post("/predict", json=missing).status_code == 422


def read_messages(consumer, count):
    deadline = monotonic() + 12
    messages = []
    while len(messages) < count and monotonic() < deadline:
        message = consumer.poll(0.25)
        if message is not None and not message.error():
            messages.append(message)
    assert len(messages) == count
    return messages


def test_kafka_replay_scoring_and_invalid_delivery(model_and_data):
    run, manifest = model_and_data
    events = list(replay.replay_events(run, manifest))
    assert [event["step"] for event in events] == [595, 595, 596]
    assert all("isFraud" not in event["features"] for event in events)
    assert list(replay.replay_events(run, manifest, start_step=596)) == events[-1:]
    cluster = Producer({"test.mock.num.brokers": 1})
    broker = next(iter(cluster.list_topics(timeout=3).brokers.values()))
    bootstrap = f"{broker.host}:{broker.port}"
    options = {"bootstrap.servers": bootstrap, "auto.offset.reset": "earliest", "enable.auto.commit": False}
    consumer = Consumer({**options, "group.id": "phase9-test-score"})
    output = Consumer({**options, "group.id": "phase9-test-output"})
    publisher = JsonPublisher(Producer({"bootstrap.servers": bootstrap, "enable.idempotence": True}))
    try:
        for event in events[:2]:
            publisher.enqueue("transactions", "paysim", event)
        publisher.enqueue("transactions", "paysim", {"invalid": True})
        publisher.flush()
        consumer.subscribe(["transactions"])
        messages = read_messages(consumer, 3)
        scorer = Scorer(run)
        for message in messages:
            process_message(message, consumer, publisher, scorer, "predictions", "invalid")
        committed = consumer.committed(consumer.assignment(), timeout=3)
        assert any(offset.offset == 3 for offset in committed)

        output.subscribe(["predictions", "invalid"])
        results = [(message.topic(), json.loads(message.value())) for message in read_messages(output, 3)]
        predictions = [result for topic, result in results if topic == "predictions"]
        assert {result["transaction_id"] for result in predictions} == {
            event["transaction_id"] for event in events[:2]
        }
        assert {result["alert"] for result in predictions} == {False, True}
        assert [result["reason"] for topic, result in results if topic == "invalid"] == [
            "invalid transaction schema",
        ]
    finally:
        output.close()
        consumer.close()


def test_kafka_delivery_failure_leaves_input_offset_uncommitted(model_and_data):
    run, manifest = model_and_data
    event = next(replay.replay_events(run, manifest))

    class Message:
        def topic(self):
            return "transactions"

        def partition(self):
            return 0

        def offset(self):
            return 1

        def value(self):
            return json.dumps(event).encode()

    class FailingPublisher:
        def enqueue(self, *_):
            pass

        def flush(self):
            raise RuntimeError("delivery failed")

    class CommitGuard:
        def commit(self, **_):
            pytest.fail("offset committed before output delivery")

    with pytest.raises(RuntimeError, match="delivery failed"):
        process_message(Message(), CommitGuard(), FailingPublisher(), Scorer(run), "predictions", "invalid")
