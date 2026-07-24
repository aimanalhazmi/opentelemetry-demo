import os
from dataclasses import dataclass
from datetime import datetime, timezone

from confluent_kafka import Consumer, KafkaError
from google.protobuf.json_format import MessageToDict

import demo_pb2

KAFKA_BROKER = os.environ.get("KAFKA_BROKER", "kafka:9092")
ORDERS_TOPIC = os.environ.get("ORDERS_TOPIC", "orders")


@dataclass
class OrderContext:
    order: dict
    order_id: str
    user_id: str
    trace_id: str
    event_time: datetime


def header(headers, key):
    for k, v in headers or []:
        if k == key:
            return v.decode("utf-8")
    return ""


def trace_id_from(headers):
    traceparent = header(headers, "traceparent")
    return traceparent.split("-")[1] if traceparent else ""


def build_context(msg):
    order = demo_pb2.OrderResult()
    order.ParseFromString(msg.value())
    order_dict = MessageToDict(order, preserving_proto_field_name=True)
    headers = msg.headers()
    event_time = datetime.fromtimestamp(msg.timestamp()[1] / 1000, tz=timezone.utc)
    return OrderContext(
        order=order_dict,
        order_id=order_dict.get("order_id", ""),
        user_id=header(headers, "user_id"),
        trace_id=trace_id_from(headers),
        event_time=event_time,
    )


def active_detector():
    return os.environ.get("FRAUD_DETECTOR", "rule")


def main():
    consumer = Consumer({
        "bootstrap.servers": KAFKA_BROKER,
        "group.id": "fraud-detection-router",
        "auto.offset.reset": "earliest",
    })
    consumer.subscribe([ORDERS_TOPIC])
    print(f"router: listening on {ORDERS_TOPIC} @ {KAFKA_BROKER}", flush=True)
    try:
        while True:
            msg = consumer.poll(timeout=10.0)
            if msg is None:
                continue
            if msg.error():
                if msg.error().code() != KafkaError._PARTITION_EOF:
                    print(f"router: kafka error: {msg.error()}", flush=True)
                continue
            try:
                ctx = build_context(msg)
            except Exception as e:
                print(f"router: decode failed at offset {msg.offset()}: {e}", flush=True)
                continue

            print(f"router: order={ctx.order_id} user={ctx.user_id} "
                  f"trace={ctx.trace_id} detector={active_detector()}", flush=True)
    except KeyboardInterrupt:
        print("router: shutting down", flush=True)
    finally:
        consumer.close()


if __name__ == "__main__":
    main()
