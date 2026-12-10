"""JSON delivery helpers shared by the replay producer and scoring worker."""

import json


class JsonPublisher:
    def __init__(self, producer):
        self.producer = producer
        self.delivery_error = None

    def _delivered(self, error, _message):
        if error is not None:
            self.delivery_error = error

    def enqueue(self, topic, key, payload):
        value = json.dumps(payload, allow_nan=False).encode()
        try:
            self.producer.produce(topic, key=key, value=value, on_delivery=self._delivered)
        except BufferError:
            self.flush()
            self.producer.produce(topic, key=key, value=value, on_delivery=self._delivered)
        self.producer.poll(0)

    def flush(self):
        waiting = self.producer.flush(30)
        if waiting or self.delivery_error is not None:
            raise RuntimeError(f"Kafka delivery failed: {self.delivery_error}; {waiting} messages pending.")
