"""Serving entrypoint for the fraud-detection-ml service.

Consumes the orders topic, rebuilds each order (proto value + side-channel
headers + record timestamp), runs the trained MLDetector, and logs the decision
with the ground-truth label (present only on replayed benchmark messages).

With no MODEL_PATH it serves the registered champion; the rest comes from
config.yaml. Env: KAFKA_ADDR, ORDERS_TOPIC, MODEL_PATH, FEATURE_MODE, THRESHOLD.
"""

import logging
import os

from fraud_detection.ml_detector.detector import MLDetector
from fraud_detection.serve import serialization as sz

log = logging.getLogger("fraud-detection-ml")


def buildDetector() -> MLDetector:
    threshold = os.environ.get("THRESHOLD")
    return MLDetector(
        modelPath=os.environ.get("MODEL_PATH"),
        mode=os.environ.get("FEATURE_MODE"),
        threshold=float(threshold) if threshold else None,
    )


def run() -> None:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")
    from confluent_kafka import Consumer

    bootstrap = os.environ.get("KAFKA_ADDR", "localhost:9092")
    topic = os.environ.get("ORDERS_TOPIC", "orders")
    detector = buildDetector()
    log.info("ml detector ready (mode=%s threshold=%.2f topic=%s broker=%s)",
             detector.mode, detector.threshold, topic, bootstrap)

    consumer = Consumer({
        "bootstrap.servers": bootstrap,
        "group.id": "fraud-detection-ml",
        "auto.offset.reset": "earliest",
    })
    consumer.subscribe([topic])
    try:
        while True:
            msg = consumer.poll(1.0)
            if msg is None:
                continue
            if msg.error():
                log.warning("kafka error: %s", msg.error())
                continue
            headers = dict(msg.headers() or [])
            _, timestampMs = msg.timestamp()
            record = sz.rebuildRecord(msg.value(), headers, timestampMs)
            decision = detector.score(record)
            log.info("order=%s fraud=%s score=%.3f label=%s",
                     decision.orderId, decision.isFraud, decision.confidence,
                     record.get("label", "-"))
    except KeyboardInterrupt:
        log.info("shutting down")
    finally:
        consumer.close()


if __name__ == "__main__":
    run()
