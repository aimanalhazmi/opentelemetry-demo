"""Replay a split to the Kafka orders topic.

Each record is sent as the live system would emit it, plus the side-channel:
value = OrderResult proto, timestamp = event_time, headers = dataset_only + label.

  uv run python -m fraud_detection.serve.producer --file dataset/splits/test.jsonl
"""

import argparse
import json
import os
from pathlib import Path
from typing import Iterator

from fraud_detection.serve import serialization as sz

# Broker address from KAFKA_ADDR (e.g. "kafka:9092"), as the other demo services.
defaultBootstrap = os.environ.get("KAFKA_ADDR", "localhost:9092")


def readRecords(path: str | Path) -> Iterator[dict]:
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def replay(bootstrap: str, topic: str, path: str | Path, limit: int | None = None) -> int:
    from confluent_kafka import Producer

    producer = Producer({"bootstrap.servers": bootstrap})
    sent = 0
    for record in readRecords(path):
        producer.produce(
            topic,
            key=record.get("order_id", "").encode("utf-8"),
            value=sz.recordToOrder(record).SerializeToString(),
            headers=sz.sideChannelHeaders(record),
            timestamp=sz.eventTimeToMillis(record) or 0,
        )
        sent += 1
        if sent % 1000 == 0:
            producer.poll(0)
        if limit and sent >= limit:
            break
    producer.flush()
    return sent


def main() -> None:
    parser = argparse.ArgumentParser(description="Replay a split to the orders topic.")
    parser.add_argument("--bootstrap", default=defaultBootstrap)
    parser.add_argument("--topic", default="orders")
    parser.add_argument("--file", default="dataset/splits/test.jsonl")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    sent = replay(args.bootstrap, args.topic, args.file, args.limit)
    print(f"produced {sent} records to '{args.topic}'")


if __name__ == "__main__":
    main()
