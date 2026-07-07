#!/usr/bin/env python3
"""
inject_capture.py — drive labeled test orders through the fraud detection
pipeline and record the verdicts that come back.

Flow:
    1. Load test orders from a JSON array (.json) or newline-delimited JSON
       (.jsonl, e.g. the fraud-shared branch's test.jsonl after running it
       through adapt_shared_split.py) file. Only the input fields are
       injected — ground-truth labels (is_fraudulent) ride along in memory
       for scoring but are never sent to the agent.
    2. Serialize each order as an OrderResult protobuf (same wire format the
       checkout service produces) and publish it to the `orders` topic.
    3. Consume the `fraud-verdicts` topic and collect every verdict that
       matches an injected order_id, until a configurable timeout elapses.
    4. Write one record per (order_id, verdict) pair — or a
       "no verdict received" record for orders nothing responded to — to a
       CSV or JSON file.
    5. Join captured verdicts back to the held-out labels and print/write
       precision, recall, F1, and a confusion matrix per detection mechanism.

LEAKAGE GUARD: this script is meant to inject the held-out test split only
(test_orders.jsonl) — the agent's tools only ever see the training split via
reference.db. See the redesign spec, §3.

Usage:
    python -m fraud_detection_agent.inject_capture --orders orders.sample.json
    python -m fraud_detection_agent.inject_capture --orders test_orders.jsonl --timeout 90 --output results.json

    # Config via env vars instead of flags:
    KAFKA_BROKER=localhost:9092 ORDERS_TOPIC=orders VERDICT_TOPIC=fraud-verdicts \\
        CAPTURE_TIMEOUT_SECONDS=60 python -m fraud_detection_agent.inject_capture --orders orders.sample.json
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

from fraud_detection_agent import demo_pb2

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

    Two source shapes are both supported here, since this is the single
    mapping point for whatever the OrderResult schema currently is:

      - the original demo-shop shape (order_id, shipping_address, items,
        ...) used by orders.sample.json:
            {
              "order_id": "test-001",
              "shipping_tracking_id": "TRACK-TEST001",       # optional
              "shipping_address": {
                "street_address": "...", "city": "...", "state": "...",
                "country": "...", "zip_code": "..."
              },
              "shipping_cost_usd": 15.0,                      # optional
              "items": [
                {"product_id": "9SIQT8TOJO", "quantity": 3, "unit_price_usd": 452.50}
              ]
            }

      - the fraud-dataset shape produced by adapt_shared_split.py (from the
        fraud-shared branch's canonical split):
            {
              "order_id": "T00123",
              "transaction_amount": 1234.56,
              "account_age_days": 12,
              "transaction_hour": 3,
              ... passthrough fields for the other detection mechanisms ...
            }

    Fraud-signal fields not present in the input are left UNSET on the proto
    (not defaulted to 0) — these are proto3 `optional` fields, so an unset
    field is indistinguishable from organic checkout traffic that never
    populates them, which is exactly the semantics agent.py's HasField()
    check relies on.

    label / reason / is_fraudulent fields, if present, are ignored by this
    function — ground truth is used only for scoring (see compute_scores),
    never sent to the agent.
    """
    order_id = order["order_id"]
    tracking_id = order.get("shipping_tracking_id") or f"TRACK-{order_id[-8:].upper()}"

    addr = order.get("shipping_address")
    if not isinstance(addr, dict):
        # The fraud-dataset shape carries shipping_address as a plain string
        # (passthrough from fraud-shared's native records, for other
        # detection mechanisms) -- not the structured {street_address, ...}
        # shape this proto field expects. Nothing here consumes it either way.
        addr = {}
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

    proto_order = demo_pb2.OrderResult(
        order_id=order_id,
        shipping_tracking_id=tracking_id,
        shipping_cost=_dollars_to_money(order.get("shipping_cost_usd", 0.0)),
        shipping_address=shipping_address,
        items=items,
    )

    if order.get("transaction_amount") is not None:
        proto_order.transaction_amount = float(order["transaction_amount"])
    if order.get("account_age_days") is not None:
        proto_order.account_age_days = int(order["account_age_days"])
    if order.get("transaction_hour") is not None:
        proto_order.transaction_hour = int(order["transaction_hour"])

    return proto_order


def summarize_order(order: dict) -> str:
    """Compact human-readable summary of an injected order's input fields."""
    if "transaction_amount" in order:
        parts = [f"amount=${float(order['transaction_amount']):,.2f}"]
        if "account_age_days" in order:
            parts.append(f"account_age={order['account_age_days']}d")
        if "transaction_hour" in order:
            parts.append(f"hour={order['transaction_hour']}")
        return ", ".join(parts)

    addr = order.get("shipping_address", {})
    items = order.get("items", [])
    item_strs = [f"{it['quantity']}x {it['product_id']}" for it in items]
    total = sum(it["quantity"] * it["unit_price_usd"] for it in items)
    destination = f"{addr.get('city', '?')}, {addr.get('country', '?')}"
    return f"{', '.join(item_strs)} -> {destination} (${total:,.2f})"


# ---------------------------------------------------------------------------
# Loading test orders
# ---------------------------------------------------------------------------

def _read_orders_file(path: str) -> list:
    """Read a JSON array (.json) or newline-delimited JSON (.jsonl) file of orders."""
    if path.endswith(".jsonl"):
        orders = []
        with open(path, "r") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    orders.append(json.loads(line))
                except json.JSONDecodeError as e:
                    raise ValueError(f"{path}:{line_num}: invalid JSON: {e}")
        return orders

    with open(path, "r") as f:
        orders = json.load(f)
    if not isinstance(orders, list):
        raise ValueError(f"{path} must contain a JSON array of order objects")
    return orders


def load_orders(path: str) -> list:
    orders = _read_orders_file(path)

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
# Scoring
#
# Ground-truth labels are used ONLY here, to join against captured verdicts
# for scoring — they are never sent to the agent (json_order_to_proto never
# reads is_fraudulent/label/reason).
# ---------------------------------------------------------------------------

def _coerce_bool(value):
    """
    Robustly coerce a mechanism's is_fraudulent value to True/False/None.

    Different mechanisms (rule engine, XGBoost, LLM agent) aren't guaranteed
    to emit a native JSON boolean — plain `bool(value)` would treat the
    string "false" as truthy, silently corrupting scores. Returns None for
    anything unrecognized so the caller can exclude it rather than guess.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "1", "yes", "fraud", "fraudulent"):
            return True
        if v in ("false", "0", "no", "not_fraud", "legit"):
            return False
    return None


def compute_scores(orders: list, captured: dict) -> dict:
    """
    Join captured verdicts back to the held-out ground-truth labels and
    compute precision/recall/F1 and a confusion matrix, broken out per
    mechanism — multiple detection approaches (rule engine, XGBoost, LLM
    agent) may each publish a verdict for the same order, and pooling them
    into one matrix would conflate different systems' predictions.
    """
    labels = {}
    for order in orders:
        if not isinstance(order, dict):
            continue
        order_id = order.get("order_id")
        label = order.get("is_fraudulent")
        if order_id is not None and label is not None:
            labels[order_id] = _coerce_bool(label)

    per_mechanism_pairs: dict = {}
    unscored = 0
    for order_id, verdicts in captured.items():
        actual = labels.get(order_id)
        if actual is None:
            continue  # no ground-truth label available for this order
        for verdict in verdicts:
            mechanism = verdict.get("mechanism", "unknown")
            predicted = _coerce_bool(verdict.get("is_fraudulent"))
            if predicted is None:
                unscored += 1
                continue
            per_mechanism_pairs.setdefault(mechanism, []).append((predicted, actual))

    per_mechanism = {}
    for mechanism, pairs in per_mechanism_pairs.items():
        tp = sum(1 for p, a in pairs if p and a)
        fp = sum(1 for p, a in pairs if p and not a)
        fn = sum(1 for p, a in pairs if not p and a)
        tn = sum(1 for p, a in pairs if not p and not a)

        precision = tp / (tp + fp) if (tp + fp) else None
        recall = tp / (tp + fn) if (tp + fn) else None
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision is not None and recall is not None and (precision + recall) > 0
            else None
        )

        per_mechanism[mechanism] = {
            "n_scored":         len(pairs),
            "precision":        round(precision, 3) if precision is not None else None,
            "recall":           round(recall, 3) if recall is not None else None,
            "f1":               round(f1, 3) if f1 is not None else None,
            "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        }

    n_with_labels = len(labels)
    n_with_any_verdict = sum(1 for oid, vs in captured.items() if vs and oid in labels)
    coverage = n_with_any_verdict / n_with_labels if n_with_labels else None

    return {
        "per_mechanism":                              per_mechanism,
        "n_orders_with_labels":                       n_with_labels,
        "n_orders_with_any_verdict":                  n_with_any_verdict,
        "coverage":                                   round(coverage, 3) if coverage is not None else None,
        "n_verdicts_with_unrecognized_is_fraudulent": unscored,
    }


def print_scores(scores: dict) -> None:
    print("\n" + "=" * 60)
    print("SCORING (held-out test labels — never sent to the agent)")
    print("=" * 60)
    print(f"Orders with ground-truth labels : {scores['n_orders_with_labels']}")
    print(f"Orders with >=1 verdict          : {scores['n_orders_with_any_verdict']}")
    print(f"Coverage                         : {scores['coverage']}")
    if scores["coverage"] is not None and scores["coverage"] < 1.0:
        print("  (NOTE: precision/recall below are computed only over orders that "
              "received a verdict — a mechanism with low coverage may look better "
              "or worse than it really is on the full test set.)")
    if scores["n_verdicts_with_unrecognized_is_fraudulent"]:
        print(f"Verdicts with unrecognized is_fraudulent value (excluded from scoring): "
              f"{scores['n_verdicts_with_unrecognized_is_fraudulent']}")

    if not scores["per_mechanism"]:
        print("\nNo mechanism produced any scoreable verdict.")

    for mechanism, m in scores["per_mechanism"].items():
        cm = m["confusion_matrix"]
        print(f"\n[{mechanism}] n_scored={m['n_scored']}")
        print(f"  precision={m['precision']}  recall={m['recall']}  f1={m['f1']}")
        print(f"  confusion matrix: TP={cm['tp']}  FP={cm['fp']}  FN={cm['fn']}  TN={cm['tn']}")
    print("=" * 60)


def _default_scores_path(output_path: str) -> str:
    base, _ext = os.path.splitext(output_path)
    return f"{base}.scores.json"


def write_scores(scores: dict, path: str) -> None:
    with open(path, "w") as f:
        json.dump(scores, f, indent=2)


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
    parser.add_argument("--scores-output", default=None, help="Output path for the precision/recall/F1/confusion-matrix scoring JSON (default: derived from --output, e.g. capture_results.scores.json).")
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

    scores = compute_scores(orders, captured)
    print_scores(scores)
    scores_path = args.scores_output or _default_scores_path(args.output)
    write_scores(scores, scores_path)
    print(f"[main] Wrote scoring summary to {scores_path}", flush=True)


if __name__ == "__main__":
    main()
