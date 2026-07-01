#!/usr/bin/env python3
"""
inject_capture.py — drive labeled test orders through the fraud detection
pipeline and record the verdicts that come back.

Flow:
    1. Load test orders from a JSON file (input fields only — ground-truth
       labels are ignored here and joined back in later by a separate step).
    2. Serialize each order as an OrderResult protobuf (same wire format the
       checkout service produces) and publish it to the `orders` topic.
    3. Consume the `fraud-verdicts` topic and collect every verdict that
       matches an injected order_id, until a configurable timeout elapses.
    4. Write one record per (order_id, verdict) pair — or a
       "no verdict received" record for orders nothing responded to — to a
       CSV or JSON file.

Usage:
    python inject_capture.py --orders orders.sample.json
    python inject_capture.py --orders dataset/orders.json --timeout 90 --output results.json

    # Config via env vars instead of flags:
    KAFKA_BROKER=localhost:9092 ORDERS_TOPIC=orders VERDICT_TOPIC=fraud-verdicts \\
        CAPTURE_TIMEOUT_SECONDS=60 python inject_capture.py --orders orders.sample.json
"""

import argparse
import csv
import json
import os
import signal
import sys
import time
import uuid

from confluent_kafka import Consumer, KafkaError, Producer

import demo_pb2

# ---------------------------------------------------------------------------
# Defaults (overridable via CLI args or env vars; CLI args win)
# ---------------------------------------------------------------------------

DEFAULT_BROKER         = os.environ.get("KAFKA_BROKER", "localhost:9092")
DEFAULT_ORDERS_TOPIC   = os.environ.get("ORDERS_TOPIC", "orders")
DEFAULT_VERDICT_TOPIC  = os.environ.get("VERDICT_TOPIC", "fraud-verdicts")
DEFAULT_TIMEOUT        = float(os.environ.get("CAPTURE_TIMEOUT_SECONDS", "120"))


# ---------------------------------------------------------------------------
# JSON -> OrderResult mapping
#
# Single source of truth for the input-order schema. If the OrderResult
# proto or the test-dataset shape changes, this is the only function that
# needs to change.
# ---------------------------------------------------------------------------

def _dollars_to_money(amount: float, currency_code: str = "USD") -> demo_pb2.Money:
    """Convert a float dollar amount into a Money protobuf message."""
    units = int(amount)
    nanos = round((amount - units) * 1_000_000_000)
    return demo_pb2.Money(currency_code=currency_code, units=units, nanos=nanos)


def json_order_to_proto(order: dict) -> demo_pb2.OrderResult:
    """
    Map a single JSON test-order record to an OrderResult protobuf.

    Expected input shape (label/reason fields, if present, are ignored):
        {
          "order_id": "test-001",
          "shipping_tracking_id": "TRACK-TEST001",       # optional
          "shipping_address": {
            "street_address": "...", "city": "...", "state": "...",
            "country": "...", "zip_code": "..."
          },
          "shipping_cost_usd": 15.0,                      # optional, default 0.0
          "items": [
            {"product_id": "9SIQT8TOJO", "quantity": 3, "unit_price_usd": 452.50}
          ],
          "label": "fraud",           # ignored by this function
          "reason": "..."             # ignored by this function
        }
    """
    order_id = order["order_id"]
    tracking_id = order.get("shipping_tracking_id") or f"TRACK-{order_id[-8:].upper()}"

    addr = order.get("shipping_address", {})
    shipping_address = demo_pb2.Address(
        street_address=addr.get("street_address", ""),
        city=addr.get("city", ""),
        state=addr.get("state", ""),
        country=addr.get("country", ""),
        zip_code=addr.get("zip_code", ""),
    )

    items = [
        demo_pb2.OrderItem(
            item=demo_pb2.CartItem(
                product_id=item["product_id"],
                quantity=item["quantity"],
            ),
            cost=_dollars_to_money(item["unit_price_usd"]),
        )
        for item in order.get("items", [])
    ]

    return demo_pb2.OrderResult(
        order_id=order_id,
        shipping_tracking_id=tracking_id,
        shipping_cost=_dollars_to_money(order.get("shipping_cost_usd", 0.0)),
        shipping_address=shipping_address,
        items=items,
    )


def summarize_order(order: dict) -> str:
    """Compact human-readable summary of an injected order's input fields."""
    addr = order.get("shipping_address", {})
    items = order.get("items", [])
    item_strs = [f"{it['quantity']}x {it['product_id']}" for it in items]
    total = sum(it["quantity"] * it["unit_price_usd"] for it in items)
    destination = f"{addr.get('city', '?')}, {addr.get('country', '?')}"
    return f"{', '.join(item_strs)} -> {destination} (${total:,.2f})"


# ---------------------------------------------------------------------------
# Loading test orders
# ---------------------------------------------------------------------------

def load_orders(path: str) -> list:
    with open(path, "r") as f:
        orders = json.load(f)
    if not isinstance(orders, list):
        raise ValueError(f"{path} must contain a JSON array of order objects")

    seen_ids = set()
    duplicates = set()
    for order in orders:
        if not isinstance(order, dict):
            continue  # surfaced separately by the injection loop's own validation
        order_id = order.get("order_id")
        if not order_id:
            continue
        if order_id in seen_ids:
            duplicates.add(order_id)
        seen_ids.add(order_id)

    if duplicates:
        raise ValueError(
            f"{path} contains duplicate order_id value(s): {sorted(duplicates)}. "
            f"Each test order must have a unique order_id — duplicates silently "
            f"corrupt captured results (double-counted rows, cross-matched "
            f"verdicts). Fix the input file and re-run."
        )

    return orders


# ---------------------------------------------------------------------------
# Injection
# ---------------------------------------------------------------------------

def _make_delivery_callback(delivery_status: dict):
    """
    Build a Kafka delivery-report callback that records the *actual* outcome
    of each produce() call — success or failure — keyed by order_id (recovered
    from the message key, since produce() itself only enqueues locally and
    tells us nothing about whether the broker accepted the message).
    """
    def _callback(err, msg):
        order_id = msg.key().decode("utf-8", errors="replace") if msg.key() else None
        if order_id is None:
            return
        if err is not None:
            delivery_status[order_id] = f"failed: {err}"
            print(f"[inject] Delivery failed for order_id={order_id}: {err}", flush=True)
        else:
            delivery_status[order_id] = "ok"
    return _callback


def inject_orders(producer: Producer, topic: str, orders: list) -> tuple:
    """
    Publish each order to the orders topic.

    Returns (inject_times, delivery_status):
      - inject_times: order_id -> timestamp when produce() was called.
        This means "queued locally", NOT "delivered" — see delivery_status.
      - delivery_status: order_id -> "ok" (broker acked it), "pending" (no
        delivery report seen yet even after flushing — broker/network issue),
        or "failed: <error>" (the broker or produce() call reported a failure).

    A bad record (missing fields, serialization error) is logged and
    skipped rather than aborting the whole run.
    """
    inject_times = {}
    delivery_status = {}
    delivery_callback = _make_delivery_callback(delivery_status)
    for order in orders:
        if not isinstance(order, dict):
            print(f"[inject] Skipping malformed order entry (not a JSON object): {order!r}", flush=True)
            continue
        order_id = order.get("order_id")
        if not order_id:
            print(f"[inject] Skipping order with no order_id: {order!r}", flush=True)
            continue
        try:
            proto_order = json_order_to_proto(order)
            payload = proto_order.SerializeToString()
        except Exception as e:
            print(f"[inject] Failed to build/serialize order {order_id}: {e}", flush=True)
            continue

        try:
            t0 = time.time()
            producer.produce(
                topic,
                key=order_id.encode("utf-8"),
                value=payload,
                callback=delivery_callback,
            )
            inject_times[order_id] = t0
            delivery_status.setdefault(order_id, "pending")
            print(f"[inject] order_id={order_id} -> topic={topic}", flush=True)
        except BufferError:
            print(f"[inject] Local queue full, flushing before retrying {order_id}...", flush=True)
            producer.flush(5)
            try:
                t0 = time.time()
                producer.produce(
                    topic,
                    key=order_id.encode("utf-8"),
                    value=payload,
                    callback=delivery_callback,
                )
                inject_times[order_id] = t0
                delivery_status[order_id] = "pending"
            except Exception as e:
                print(f"[inject] Giving up on order {order_id}: {e}", flush=True)
                delivery_status[order_id] = f"failed: {e}"
        except Exception as e:
            print(f"[inject] Produce failed for order {order_id}: {e}", flush=True)
            delivery_status[order_id] = f"failed: {e}"

        producer.poll(0)  # serve delivery callbacks without blocking

    remaining = producer.flush(10)
    if remaining > 0:
        print(
            f"[inject] {remaining} message(s) still undelivered after flush "
            f"timeout — their delivery_status will remain 'pending' unless a "
            f"later flush() call resolves them.",
            flush=True,
        )
    return inject_times, delivery_status


# ---------------------------------------------------------------------------
# Capture
# ---------------------------------------------------------------------------

class ShutdownRequested(Exception):
    """Raised from the SIGINT handler to unwind the capture loop cleanly."""


def _install_sigint_handler():
    def _handler(signum, frame):
        raise ShutdownRequested()
    signal.signal(signal.SIGINT, _handler)


def _seek_consumer_to_end(consumer: Consumer, topic: str, poll_timeout: float = 5.0) -> None:
    """
    Assign partitions and seek to the current end offset so this run only
    sees verdicts published after capture starts, regardless of consumer
    group history.
    """
    deadline = time.time() + poll_timeout
    while not consumer.assignment() and time.time() < deadline:
        consumer.poll(0.2)

    if not consumer.assignment():
        raise RuntimeError(
            f"Timed out after {poll_timeout}s waiting for partition assignment "
            f"on topic '{topic}'. The topic may not exist yet, or the broker/"
            f"group coordinator is slow to respond. Without an assignment the "
            f"seek-to-end guard can't run, and capture would silently fall back "
            f"to auto.offset.reset semantics — missing verdicts from any "
            f"mechanism that responds quickly. Aborting instead of proceeding "
            f"with an unverified consumer position."
        )

    for tp in consumer.assignment():
        low, high = consumer.get_watermark_offsets(tp, timeout=5.0)
        tp.offset = high
        consumer.seek(tp)


def capture_verdicts(consumer: Consumer, pending_order_ids: set, timeout: float) -> dict:
    """
    Consume the verdicts topic until `timeout` seconds have elapsed since
    capture started. Returns order_id -> list of verdict dicts (each
    verdict dict also carries a "_captured_at" epoch timestamp).

    Every verdict for a matching order_id is kept — multiple detection
    mechanisms (rule engine, XGBoost, LLM agent, ...) may each publish a
    verdict for the same order, and this run should see all of them.
    """
    captured: dict = {order_id: [] for order_id in pending_order_ids}
    deadline = time.time() + timeout

    while time.time() < deadline:
        msg = consumer.poll(timeout=1.0)
        if msg is None:
            continue

        if msg.error():
            code = msg.error().code()
            if code == KafkaError._PARTITION_EOF:
                continue
            print(f"[capture] Kafka error: {msg.error()}", flush=True)
            continue

        key = msg.key().decode("utf-8", errors="replace") if msg.key() else None

        try:
            verdict = json.loads(msg.value())
        except Exception as e:
            print(f"[capture] Failed to parse verdict message (key={key}): {e}", flush=True)
            continue

        order_id = verdict.get("order_id") or key
        if order_id not in captured:
            # Verdict for an order we didn't inject this run — ignore.
            continue

        verdict["_captured_at"] = time.time()
        captured[order_id].append(verdict)
        print(
            f"[capture] verdict for order_id={order_id} "
            f"mechanism={verdict.get('mechanism', 'unknown')} "
            f"is_fraudulent={verdict.get('is_fraudulent')}",
            flush=True,
        )

    return captured


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

def build_results(orders: list, inject_times: dict, captured: dict, delivery_status: dict) -> list:
    """
    Merge injection metadata with captured verdicts into one flat list of
    records — one record per (order_id, verdict), a "delivery_failed" record
    for orders that never actually reached the broker, or a single
    "no verdict received" record for orders nobody responded to.
    """
    results = []
    for order in orders:
        if not isinstance(order, dict):
            continue  # already skipped/logged during injection
        order_id = order.get("order_id")
        if order_id not in inject_times:
            continue  # never successfully queued for injection

        inject_time = inject_times[order_id]
        input_summary = summarize_order(order)

        status = delivery_status.get(order_id, "unknown")
        if status.startswith("failed"):
            results.append({
                "order_id":        order_id,
                "status":          "delivery_failed",
                "input_summary":   input_summary,
                "mechanism":       None,
                "is_fraudulent":   None,
                "confidence":      None,
                "reason":          status,
                "tools_used":      None,
                "latency_seconds": None,
            })
            continue

        verdicts = captured.get(order_id, [])

        if not verdicts:
            results.append({
                "order_id":        order_id,
                "status":          "no_verdict_received",
                "input_summary":   input_summary,
                "mechanism":       None,
                "is_fraudulent":   None,
                "confidence":      None,
                "reason":          None,
                "tools_used":      None,
                "latency_seconds": None,
            })
            continue

        for verdict in verdicts:
            captured_at = verdict.get("_captured_at", inject_time)
            results.append({
                "order_id":        order_id,
                "status":          "ok",
                "input_summary":   input_summary,
                "mechanism":       verdict.get("mechanism", "unknown"),
                "is_fraudulent":   verdict.get("is_fraudulent"),
                "confidence":      verdict.get("confidence"),
                "reason":          verdict.get("reason"),
                "tools_used":      verdict.get("tools_used"),
                "latency_seconds": round(captured_at - inject_time, 3),
            })

    return results


def write_results(results: list, path: str) -> None:
    ext = os.path.splitext(path)[1].lower()

    if ext == ".json":
        with open(path, "w") as f:
            json.dump(results, f, indent=2)
        return

    # Default to CSV for .csv or any other/no extension.
    fieldnames = [
        "order_id", "status", "input_summary", "mechanism",
        "is_fraudulent", "confidence", "reason", "tools_used", "latency_seconds",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            row = dict(row)
            if isinstance(row.get("tools_used"), list):
                row["tools_used"] = "|".join(row["tools_used"])
            writer.writerow(row)


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--orders", required=True, help="Path to a JSON file containing a list of test orders.")
    parser.add_argument("--broker", default=DEFAULT_BROKER, help=f"Kafka bootstrap broker(s) (default: {DEFAULT_BROKER}).")
    parser.add_argument("--orders-topic", default=DEFAULT_ORDERS_TOPIC, help=f"Topic to inject orders into (default: {DEFAULT_ORDERS_TOPIC}).")
    parser.add_argument("--verdict-topic", default=DEFAULT_VERDICT_TOPIC, help=f"Topic to capture verdicts from (default: {DEFAULT_VERDICT_TOPIC}).")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT, help=f"Seconds to wait for verdicts after injection completes (default: {DEFAULT_TIMEOUT}).")
    parser.add_argument("--output", default="capture_results.csv", help="Output path (.csv or .json); default: capture_results.csv.")
    parser.add_argument("--group-id", default=None, help="Kafka consumer group id (default: a fresh random id per run).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    _install_sigint_handler()

    orders = load_orders(args.orders)
    print(f"[main] Loaded {len(orders)} orders from {args.orders}", flush=True)

    group_id = args.group_id or f"inject-capture-{uuid.uuid4().hex[:8]}"
    producer = Producer({"bootstrap.servers": args.broker})
    consumer = Consumer({
        "bootstrap.servers":  args.broker,
        "group.id":           group_id,
        "auto.offset.reset":  "latest",
        "enable.auto.commit": False,
    })

    inject_times = {}
    delivery_status = {}
    captured = {}
    try:
        consumer.subscribe([args.verdict_topic])
        _seek_consumer_to_end(consumer, args.verdict_topic)

        inject_times, delivery_status = inject_orders(producer, args.orders_topic, orders)
        print(f"[main] Injected {len(inject_times)}/{len(orders)} orders, "
              f"waiting up to {args.timeout}s for verdicts...", flush=True)

        captured = capture_verdicts(consumer, set(inject_times.keys()), args.timeout)
    except ShutdownRequested:
        print("\n[main] Ctrl-C received — shutting down and writing partial results...", flush=True)
    finally:
        consumer.close()
        producer.flush(5)

    missing = [oid for oid, vs in captured.items() if not vs]
    if missing:
        now = time.time()
        print(f"[main] No verdict received for {len(missing)} order(s) within "
              f"the {args.timeout}s capture window:", flush=True)
        for oid in missing:
            status = delivery_status.get(oid, "unknown")
            if status.startswith("failed"):
                note = "never reached the broker (delivery_failed) — genuinely silent, not a timing issue"
            else:
                waited = round(now - inject_times.get(oid, now), 1)
                note = (
                    f"delivered but no verdict after ~{waited}s — possibly still in "
                    f"flight (a slow mechanism could respond after this run exits); "
                    f"re-run with a longer --timeout to confirm before treating this "
                    f"as a genuine detection miss"
                )
            print(f"    order_id={oid}: {note}", flush=True)

    results = build_results(orders, inject_times, captured, delivery_status)
    write_results(results, args.output)
    print(f"[main] Wrote {len(results)} record(s) to {args.output}", flush=True)


if __name__ == "__main__":
    main()
