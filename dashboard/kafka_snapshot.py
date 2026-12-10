"""Read a bounded Kafka snapshot without changing the scorer's consumer offsets."""

import json
from time import monotonic
from uuid import uuid4

from confluent_kafka import Consumer, KafkaException, TopicPartition


def open_snapshot(bootstrap, topic, *, tail=0, timeout=4):
    consumer = Consumer({
        "bootstrap.servers": bootstrap, "group.id": f"fraudguard-observer-{uuid4().hex}",
        "enable.auto.commit": False, "enable.partition.eof": False,
    })
    try:
        metadata = consumer.list_topics(timeout=timeout).topics.get(topic)
        if metadata is None or metadata.error is not None:
            raise RuntimeError(f"Kafka topic {topic} is unavailable.")
        offsets = []
        high_offsets = {}
        for partition in metadata.partitions:
            low, high = consumer.get_watermark_offsets(TopicPartition(topic, partition), timeout=timeout)
            offsets.append(TopicPartition(topic, partition, max(low, high - tail)))
            high_offsets[partition] = high
        consumer.assign(offsets)
        return consumer, high_offsets
    except (KafkaException, RuntimeError):
        consumer.close()
        raise


def read_recent(bootstrap, topic, *, limit=30):
    consumer, high_offsets = open_snapshot(bootstrap, topic, tail=limit)
    try:
        deadline = monotonic() + 4
        rows = []
        while monotonic() < deadline:
            message = consumer.poll(0.25)
            if message is None:
                positions = consumer.position(consumer.assignment())
                if all(position.offset >= high_offsets[position.partition] for position in positions):
                    break
                continue
            if message.error():
                raise KafkaException(message.error())
            if message.offset() >= high_offsets[message.partition()]:
                continue
            payload = json.loads(message.value())
            rows.append((message.timestamp()[1], message.partition(), message.offset(), payload))
        rows.sort(key=lambda row: row[:3], reverse=True)
        return [row[3] for row in rows[:limit]]
    finally:
        consumer.close()
