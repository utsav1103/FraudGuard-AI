"""Publish chronological, unlabeled PaySim test events to Kafka."""

from argparse import ArgumentParser
from pathlib import Path

from confluent_kafka import Producer
import numpy as np
import pandas as pd

from configs.settings import EXPERIMENT_MANIFEST_PATH, PROJECT_ROOT, TIME_COLUMN
from src.artifact_manager import calculate_file_checksum, load_json_artifact, verify_file_checksum
from src.data_loader import load_feature_dataset
from src.inference import Scorer
from streaming.kafka_io import JsonPublisher


def replay_events(model_run, manifest_path=EXPERIMENT_MANIFEST_PATH, *, start_step=None, end_step=None):
    scorer = Scorer(model_run)
    model = scorer.selected
    experiment = load_json_artifact(manifest_path)
    dataset = experiment["dataset"]["processed_dataset"]
    if (model.dataset_sha256 != dataset["sha256"]
            or model.phase4_manifest_sha256 != calculate_file_checksum(manifest_path)):
        raise ValueError("Replay must use the selected model's Phase 4 dataset and manifest.")
    features = scorer.features
    dataset_path = PROJECT_ROOT / dataset["path"]
    verify_file_checksum(dataset_path, dataset["sha256"])
    test = experiment["splits"]["test"]
    first = test["start_step"]
    if model.effective_after_step is not None:
        first = max(first, model.effective_after_step + 1)
    start = first if start_step is None else start_step
    end = test["end_step"] if end_step is None else end_step
    if first > test["end_step"] and start_step is None and end_step is None:
        return
    if not first <= start <= end <= test["end_step"]:
        raise ValueError("Replay steps must be in the test period after any promotion cutoff.")

    counters = {}
    for chunk_start in range(start, end + 1, 24):
        frame = load_feature_dataset(
            dataset_path, columns=[TIME_COLUMN, *features],
            filters=[(TIME_COLUMN, ">=", chunk_start), (TIME_COLUMN, "<=", min(end, chunk_start + 23))],
        ).sort_values(TIME_COLUMN, kind="stable")
        for raw_step, *values in frame.itertuples(index=False, name=None):
            step = int(raw_step)
            counters[step] = counters.get(step, 0) + 1
            payload = {
                name: None if pd.isna(value) else value.item() if isinstance(value, np.generic) else value
                for name, value in zip(features, values, strict=True)
            }
            yield {
                "transaction_id": f"paysim-{dataset['sha256'][:12]}-{step}-{counters[step]}",
                "step": step,
                "features": payload,
            }


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-run", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=EXPERIMENT_MANIFEST_PATH)
    parser.add_argument("--bootstrap-servers", default="localhost:9092")
    parser.add_argument("--topic", default="fraudguard.transactions")
    parser.add_argument("--start-step", type=int)
    parser.add_argument("--end-step", type=int)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    publisher = JsonPublisher(Producer({
        "bootstrap.servers": args.bootstrap_servers, "enable.idempotence": True,
        "message.timeout.ms": 25000,
    }))
    count = 0
    for event in replay_events(
        args.model_run, args.manifest, start_step=args.start_step, end_step=args.end_step,
    ):
        publisher.enqueue(args.topic, "paysim", event)
        count += 1
        if count % 1000 == 0:
            publisher.flush()
        if count == args.limit:
            break
    publisher.flush()
    print(f"Published {count} transactions to {args.topic}.")


if __name__ == "__main__":
    main()
