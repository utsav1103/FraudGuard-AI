"""Score Kafka events and commit input offsets after output delivery."""

from argparse import ArgumentParser
from pathlib import Path

from confluent_kafka import Consumer, Producer
from pydantic import ValidationError

from src.inference import InvalidFeatures, Scorer, Transaction
from streaming.kafka_io import JsonPublisher


def process_message(message, consumer, publisher, scorer, output_topic, invalid_topic):
    source = {
        "topic": message.topic(), "partition": message.partition(), "offset": message.offset(),
    }
    source_key = f"{source['topic']}:{source['partition']}:{source['offset']}"
    payload = message.value()
    try:
        transaction = Transaction.model_validate_json(payload or b"")
        prediction = scorer.predict(transaction)
    except (ValidationError, InvalidFeatures) as error:
        # Keep invalid request values out of the error topic.
        reason = "invalid transaction schema" if isinstance(error, ValidationError) else "invalid model features"
        publisher.enqueue(invalid_topic, source_key, {"source": source, "reason": reason})
    else:
        prediction["source"] = source
        publisher.enqueue(output_topic, transaction.transaction_id, prediction)

    publisher.flush()
    offsets = consumer.commit(message=message, asynchronous=False)
    for offset in offsets:
        if offset.error is not None:
            raise RuntimeError(f"Kafka offset commit failed: {offset.error}")


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--model-run", type=Path, required=True)
    parser.add_argument("--bootstrap-servers", default="localhost:9092")
    parser.add_argument("--input-topic", default="fraudguard.transactions")
    parser.add_argument("--output-topic", default="fraudguard.predictions")
    parser.add_argument("--invalid-topic", default="fraudguard.invalid")
    parser.add_argument("--group-id", default="fraudguard-scorers")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if len({args.input_topic, args.output_topic, args.invalid_topic}) != 3:
        parser.error("Input, output, and invalid topics must be distinct")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")

    scorer = Scorer(args.model_run)
    publisher = JsonPublisher(Producer({
        "bootstrap.servers": args.bootstrap_servers, "enable.idempotence": True,
        "message.timeout.ms": 25000,
    }))
    consumer = Consumer({
        "bootstrap.servers": args.bootstrap_servers,
        "group.id": args.group_id,
        "auto.offset.reset": "earliest",
        "enable.auto.commit": False,
    })
    try:
        consumer.subscribe([args.input_topic])
        count = 0
        while args.limit is None or count < args.limit:
            message = consumer.poll(1)
            if message is None:
                continue
            if message.error():
                raise RuntimeError(str(message.error()))
            process_message(message, consumer, publisher, scorer, args.output_topic, args.invalid_topic)
            count += 1
    except KeyboardInterrupt:
        pass
    finally:
        consumer.close()


if __name__ == "__main__":
    main()
