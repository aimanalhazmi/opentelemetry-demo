import json
import os
import time

from confluent_kafka import Consumer, KafkaError, Producer

import demo_pb2
from fraud_detection_rule_based.rules import build_rule_based_verdict


ORDERS_TOPIC = os.environ.get("ORDERS_TOPIC", "orders")
VERDICT_TOPIC = os.environ.get("VERDICT_TOPIC", "fraud-verdicts")


def _money_to_dict(money) -> dict:
    return {
        "currency_code": money.currency_code,
        "units": money.units,
        "nanos": money.nanos,
    }


def _address_to_dict(address) -> dict:
    return {
        "street_address": address.street_address,
        "city": address.city,
        "state": address.state,
        "country": address.country,
        "zip_code": address.zip_code,
    }


def _order_to_dict(order: demo_pb2.OrderResult) -> dict:
    order_dict = {
        "order_id": order.order_id,
        "shipping_tracking_id": order.shipping_tracking_id,
        "shipping_cost": _money_to_dict(order.shipping_cost),
        "shipping_address": _address_to_dict(order.shipping_address),
        "items": [
            {
                "item": {
                    "product_id": item.item.product_id,
                    "quantity": item.item.quantity,
                },
                "cost": _money_to_dict(item.cost),
            }
            for item in order.items
        ],
    }

    for field_name in ("transaction_amount", "account_age_days", "transaction_hour"):
        if order.HasField(field_name):
            order_dict[field_name] = getattr(order, field_name)

    return order_dict


def _make_consumer(kafka_broker: str) -> Consumer:
    return Consumer(
        {
            "bootstrap.servers": kafka_broker,
            "group.id": os.environ.get("RULE_BASED_GROUP_ID", "rule-based-fraud-detection"),
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
        }
    )


def _make_producer(kafka_broker: str) -> Producer:
    return Producer({"bootstrap.servers": kafka_broker})


def _publish_verdict(producer: Producer, verdict: dict) -> None:
    producer.produce(
        VERDICT_TOPIC,
        key=verdict["order_id"].encode("utf-8"),
        value=json.dumps(verdict).encode("utf-8"),
    )
    producer.poll(0)


def run() -> None:
    kafka_broker = os.environ.get("KAFKA_BROKER", "kafka:9092")
    consumer = _make_consumer(kafka_broker)
    producer = _make_producer(kafka_broker)
    consumer.subscribe([ORDERS_TOPIC])

    print(f"[rule-based] Kafka broker  : {kafka_broker}", flush=True)
    print(f"[rule-based] Orders topic  : {ORDERS_TOPIC}", flush=True)
    print(f"[rule-based] Verdict topic : {VERDICT_TOPIC}", flush=True)

    try:
        while True:
            msg = consumer.poll(timeout=1.0)
            if msg is None:
                continue

            if msg.error():
                code = msg.error().code()
                if code == KafkaError._PARTITION_EOF:
                    continue
                if code == KafkaError.UNKNOWN_TOPIC_OR_PART:
                    print(f"[rule-based] Waiting for '{ORDERS_TOPIC}' topic...", flush=True)
                    time.sleep(3)
                    continue
                print(f"[rule-based] Kafka error: {msg.error()}", flush=True)
                continue

            order = demo_pb2.OrderResult()
            try:
                order.ParseFromString(msg.value())
            except Exception as exc:
                print(f"[rule-based] Protobuf parse error at offset {msg.offset()}: {exc}", flush=True)
                continue

            order_dict = _order_to_dict(order)
            verdict = build_rule_based_verdict(order_dict, order.order_id)
            _publish_verdict(producer, verdict)

            flag = "FRAUD" if verdict["is_fraudulent"] else "OK"
            print(
                f"[rule-based] {flag} | order_id={order.order_id} "
                f"confidence={verdict['confidence']} reason={verdict['reason']}",
                flush=True,
            )
            consumer.commit(message=msg, asynchronous=True)

    except KeyboardInterrupt:
        print("\n[rule-based] Stopping.", flush=True)
    finally:
        consumer.close()
        producer.flush()


if __name__ == "__main__":
    run()
