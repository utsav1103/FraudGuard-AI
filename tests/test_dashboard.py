from pathlib import Path
import socket
from threading import Thread
from time import monotonic, sleep

from confluent_kafka import Consumer, Producer
from streamlit.testing.v1 import AppTest
import uvicorn

from api.main import create_app
from dashboard.kafka_snapshot import read_recent
from dashboard.smoke import run_smoke
from src.inference import Scorer
from streaming.kafka_io import JsonPublisher
from streaming.replay import replay_events
from streaming.score import process_message
from tests.test_serving import model_and_data


def test_dashboard_reads_committed_monitoring_report(tmp_path, monkeypatch):
    project = Path(__file__).resolve().parents[1]
    report = project / "reports/drift_monitoring/20261210T102858Z-ee2fb9b0"
    (tmp_path / report.name).symlink_to(report, target_is_directory=True)
    monkeypatch.setenv("FRAUDGUARD_REPORTS_DIR", str(tmp_path))
    app = AppTest.from_file(str(project / "dashboard/app.py")).run()
    assert not app.exception
    assert app.title[0].value == "FraudGuard AI"
    metrics = {metric.label: metric.value for metric in app.metric}
    assert metrics["Transactions"] == "123,580"
    assert metrics["Labels available"] == "5"
    assert len(app.dataframe[0].value) == 41


def test_http_to_kafka_smoke_and_dashboard_snapshot(model_and_data):
    model_run, manifest = model_and_data
    event = next(replay_events(model_run, manifest))

    # Local broker protocol implementation supplied by librdkafka.
    cluster = Producer({"test.mock.num.brokers": 1})
    broker = next(iter(cluster.list_topics(timeout=3).brokers.values()))
    bootstrap = f"{broker.host}:{broker.port}"
    publisher = JsonPublisher(Producer({"bootstrap.servers": bootstrap, "enable.idempotence": True}))
    publisher.enqueue("fraudguard.predictions", "snapshot-seed", {"transaction_id": "snapshot-seed"})
    publisher.flush()
    consumer = Consumer({
        "bootstrap.servers": bootstrap, "group.id": "phase10-worker",
        "auto.offset.reset": "earliest", "enable.auto.commit": False,
    })
    scorer = Scorer(model_run)

    def worker():
        try:
            consumer.subscribe(["fraudguard.transactions"])
            deadline = monotonic() + 20
            while monotonic() < deadline:
                message = consumer.poll(0.25)
                if message is not None and not message.error():
                    process_message(
                        message, consumer, publisher, scorer, "fraudguard.predictions", "fraudguard.invalid",
                    )
                    return
        finally:
            consumer.close()

    app = create_app(model_run)

    @app.get("/_stcore/health")
    def dashboard_health_stub():
        return "ok"

    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        origin = f"http://127.0.0.1:{sock.getsockname()[1]}"
        server_thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        worker_thread = Thread(target=worker, daemon=True)
        server_thread.start()
        try:
            deadline = monotonic() + 5
            while not server.started and monotonic() < deadline:
                sleep(0.025)
            assert server.started
            worker_thread.start()
            result = run_smoke(model_run, origin, origin, bootstrap, event=event, timeout=14)
            assert result["alert"] is False
            assert result["transaction_id"].startswith("smoke-")
            assert [row["transaction_id"] for row in read_recent(
                bootstrap, "fraudguard.predictions", limit=1,
            )] == [result["transaction_id"]]
        finally:
            server.should_exit = True
            server_thread.join(timeout=5)
            if worker_thread.ident is not None:
                worker_thread.join(timeout=5)
