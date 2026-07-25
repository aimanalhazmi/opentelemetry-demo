import json
import os
import time
import urllib.request
import zlib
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
    # Runtime switch via flagd; falls back to env when flagd is absent.
    ofrep = os.environ.get("FLAGD_OFREP_URL", "http://flagd:8016")
    try:
        request = urllib.request.Request(
            f"{ofrep}/ofrep/v1/evaluate/flags/fraudDetector",
            data=b"{}", headers={"Content-Type": "application/json"}, method="POST",
        )
        with urllib.request.urlopen(request, timeout=2) as response:
            return json.loads(response.read())["value"]
    except Exception:
        return os.environ.get("FRAUD_DETECTOR", "rule")


def backend_url(detector):
    default = f"http://fraud-{detector}:8000/score"
    return os.environ.get(f"{detector.upper()}_SCORE_URL", default)


def money(m):
    m = m or {}
    return float(m.get("units", 0)) + float(m.get("nanos", 0)) / 1e9


def to_record(ctx):
    items = ctx.order.get("items", [])
    quantity = sum((i.get("item") or {}).get("quantity", 0) for i in items)
    amount = sum(money(i.get("cost")) * (i.get("item") or {}).get("quantity", 0) for i in items)
    address = ctx.order.get("shipping_address") or {}
    return {
        "order_id": ctx.order_id,
        "amount": amount,
        "quantity": quantity,
        "country": address.get("country", "NA"),
        "shipping_address": address.get("street_address", ""),
        "transaction_hour": ctx.event_time.hour,
        "event_time": ctx.event_time.isoformat(),
    }


def profile(user_id):
    # Stand-in for a real account service; swap this body for a lookup in production.
    seed = zlib.crc32((user_id or "").encode())
    return {"account_age_days": seed % 1000, "customer_age": 18 + seed % 62}


def enrich(record, user_id):
    account = profile(user_id)
    record["m_account_age_days"] = account["account_age_days"]
    record["m_customer_age"] = account["customer_age"]
    record["m_payment_method"] = "credit_card"
    record["m_billing_address"] = record["shipping_address"]
    record["m_device_used"] = "NA"
    record["m_ip_address"] = ""
    record["m_product_category"] = "NA"
    return record


def score(detector, record):
    data = json.dumps(record).encode()
    request = urllib.request.Request(
        backend_url(detector), data=data,
        headers={"Content-Type": "application/json"}, method="POST",
    )
    #the LLM/agent detectors make real API calls (~7s single-round,
    # more with tool rounds) and their own HTTP client already bounds hangs at 60s.
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


class _Noop:
    def add(self, *a, **k):
        pass

    def record(self, *a, **k):
        pass


def setup_metrics():
    """Verdict/failure/latency instruments exported via OTLP to the collector.

    No-op when the OTel libs or the OTLP endpoint are absent, so local runs work.
    """
    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        noop = _Noop()
        return noop, noop, noop
    from opentelemetry import metrics
    from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
    from opentelemetry.sdk.metrics.view import ExplicitBucketHistogramAggregation, View
    from opentelemetry.sdk.resources import Resource

    # Latency spans ms (rule) to tens of seconds (agent with tool rounds); the
    # default buckets are too coarse to tell them apart, so set explicit ones.
    latency_view = View(
        instrument_name="fraud.scoring.duration",
        aggregation=ExplicitBucketHistogramAggregation(
            [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60]
        ),
    )
    resource = Resource.create({"service.name": os.environ.get("OTEL_SERVICE_NAME", "fraud-router")})
    metrics.set_meter_provider(MeterProvider(
        metric_readers=[PeriodicExportingMetricReader(OTLPMetricExporter())],
        resource=resource,
        views=[latency_view],
    ))
    meter = metrics.get_meter("fraud-router")
    return (
        meter.create_counter("fraud.verdicts", description="Verdicts by detector and outcome"),
        meter.create_counter("fraud.scoring.failures", description="Scoring failures by detector"),
        meter.create_histogram("fraud.scoring.duration", unit="s", description="Scoring latency (seconds)"),
    )


def main():
    verdicts, failures, duration = setup_metrics()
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

            detector = active_detector()
            start = time.perf_counter()
            try:
                decision = score(detector, enrich(to_record(ctx), ctx.user_id))
                outcome = "fraud" if decision.get("isFraud") else "legit"
                verdicts.add(1, {"detector": detector, "outcome": outcome})
                print(f"router: order={ctx.order_id} detector={detector} verdict={decision}", flush=True)
            except Exception as e:
                failures.add(1, {"detector": detector})
                print(f"router: scoring failed order={ctx.order_id} detector={detector}: {e}", flush=True)
            finally:
                duration.record(time.perf_counter() - start, {"detector": detector})
    except KeyboardInterrupt:
        print("router: shutting down", flush=True)
    finally:
        consumer.close()


if __name__ == "__main__":
    main()
