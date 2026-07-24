import json
import os
import sqlite3
import time

from confluent_kafka import Consumer, KafkaError, Producer
from dotenv import load_dotenv

from fraud_detection_agent import demo_pb2
from fraud_detection_agent.llm_backends import make_backend
from fraud_detection_agent.tools import dispatch, open_reference_db

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MAX_TOOL_ROUNDS = 6      # hard cap on agentic loop iterations per order
VERDICT_TOPIC = "fraud-verdicts"

# Default resolves relative to this package's parent directory (not the
# process's cwd, and not this file's own directory -- this file lives in
# fraud_detection_agent/, one level below data/), so the agent finds
# data/reference.db regardless of where/how it's launched (e.g.
# `python -m fraud_detection_agent.agent` from another directory, or a
# different WORKDIR in a future container layout). Still fully overridable
# via env var.
_PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
_PROJECT_ROOT = os.path.dirname(_PACKAGE_DIR)
REFERENCE_DB_PATH = os.environ.get(
    "REFERENCE_DB_PATH", os.path.join(_PROJECT_ROOT, "data", "reference.db")
)

SYSTEM_PROMPT = """
You are a fraud detection agent for an e-commerce platform.

Your task: analyze an incoming transaction and determine whether it is fraudulent.

You have four tools, all backed by empirical fraud rates computed from a large set
of labelled historical training transactions:
- get_amount_risk_profile   : empirical fraud rate for this transaction amount's band
- get_account_tenure_risk   : empirical fraud rate for this account's age band
- get_temporal_risk         : empirical fraud rate for this hour of day (night vs day)
- find_similar_orders       : real historical precedents matching all three signals at once

Reasoning strategy:
1. Read the order's transaction amount, account age, and transaction hour.
2. Call the three calibration tools (get_amount_risk_profile, get_account_tenure_risk,
   get_temporal_risk) to get the empirical risk of each signal individually. Do not
   rely on prior knowledge or intuition about what counts as "risky" — ground every
   claim in the numbers these tools return.
3. Reason about how the signals combine. The interaction between signals matters far
   more than any single signal in isolation — for example, a brand-new account making
   a high-value purchase is much riskier than either factor alone would suggest.
4. Form a preliminary hypothesis, then call find_similar_orders to verify it against
   real precedent: confirm or revise your hypothesis based on how comparable
   historical transactions were actually labelled. If find_similar_orders reports weak
   evidence (very few precedents), weigh it accordingly rather than ignoring it.
5. Produce a verdict whose reasoning explicitly cites the specific numbers you fetched
   (e.g. band fraud rates, risk ratios, precedent fraud rate) — do not assert risk
   without a fetched number behind it.

Rules:
1. Only call tools you actually need. Stop when the evidence is sufficient.
2. You may call multiple tools in the same response when they are independent.
3. Do not apply fixed thresholds (e.g. "amount > $1000 is fraud"). The band names and
   numbers returned by the tools are descriptive statistics for you to weigh, not
   decision rules — reason freely about the combination of empirical evidence.
4. When you have reached a conclusion, respond with ONLY the JSON verdict below.
   Do not include any prose, markdown, or explanation outside the JSON object.

Required output (final response only):
{
  "is_fraudulent": <true|false>,
  "confidence": <"low"|"medium"|"high">,
  "reason": "<1-2 sentence explanation citing the specific numbers fetched>",
  "signals": ["<observation 1>", "<observation 2>"]
}

Default to false (not fraudulent) when evidence is ambiguous.
""".strip()


# ---------------------------------------------------------------------------
# Order field extraction
# ---------------------------------------------------------------------------

def _extract_signal_fields(order) -> dict | None:
    """
    Pull the three fraud-signal fields directly off the Kafka OrderResult
    message. These are optional proto fields populated only by
    inject_capture.py for evaluation — organic/live traffic from the
    checkout service has no source for them (account_age_days in particular
    has no equivalent anywhere in the live checkout flow). Returns None if
    any are absent, so the caller can fail gracefully instead of silently
    treating an unset field's zero-default as a real value.
    """
    if not (
        order.HasField("transaction_amount")
        and order.HasField("account_age_days")
        and order.HasField("transaction_hour")
    ):
        return None
    return {
        "transaction_amount": order.transaction_amount,
        "account_age_days":   order.account_age_days,
        "transaction_hour":   order.transaction_hour,
    }


def _fallback_verdict(order_id: str, reason: str) -> dict:
    """
    Safe default verdict for cases that are legitimately, deliberately
    "not fraudulent" -- e.g. an order with no fraud-signal fields to
    evaluate at all. This is a real business decision (see SYSTEM_PROMPT's
    "default to false when evidence is ambiguous"), NOT what to use when
    the model failed to produce an answer -- see _inconclusive_verdict for
    that case, which must never be conflated with a confident negative.
    """
    return {
        "order_id":      order_id,
        "is_fraudulent": False,
        "confidence":    "low",
        "reason":        reason,
        "signals":       [],
    }


def _inconclusive_verdict(order_id: str, reason: str) -> dict:
    """
    Verdict for when the model could not produce a resolvable answer, even
    after one retry (empty/unparseable final response, or the tool loop
    ran out without concluding). is_fraudulent is None, not False: this is
    NOT a "not fraudulent" prediction, it's "the model failed to answer".
    Silently resolving this to False would mean every unresolved case is
    scored as a confident negative -- for a true fraud order caught in
    this state, that's a guaranteed miss with no visibility into why.
    Callers (Kafka consumers, the Detector benchmark wrapper, dashboards)
    must check status == "inconclusive" and route these to human review /
    a re-run rather than trusting is_fraudulent as a real prediction.
    """
    return {
        "order_id":      order_id,
        "is_fraudulent": None,
        "confidence":    "low",
        "reason":        reason,
        "signals":       [],
        "status":        "inconclusive",
    }


def _finalize(verdict: dict, backend, tools_used: list, usage: dict) -> dict:
    """Attach the bookkeeping fields every verdict carries, regardless of
    which branch of analyze_order() produced it."""
    verdict["tools_used"]  = list(dict.fromkeys(tools_used))
    verdict["analyzed_at"] = int(time.time())
    verdict["provider"]    = backend.name
    verdict["usage"]       = usage
    return verdict


_VALID_CONFIDENCE = {"low", "medium", "high"}


def _try_parse_verdict(text: str, order_id: str) -> dict | None:
    """Extract and validate the JSON verdict from the model's final text
    response. Returns None on failure (caller decides whether to retry)
    instead of silently resolving to a fallback verdict."""
    try:
        cleaned = text.strip()
        # Strip markdown code fences if the model added them
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            cleaned = "\n".join(
                line for line in lines
                if not line.startswith("```")
            )
        verdict = json.loads(cleaned.strip())

        if not isinstance(verdict, dict):
            raise ValueError(f"verdict is not a JSON object: {verdict!r}")
        if not isinstance(verdict.get("is_fraudulent"), bool):
            raise ValueError(
                f"is_fraudulent must be a boolean, got {verdict.get('is_fraudulent')!r}"
            )
        if verdict.get("confidence") not in _VALID_CONFIDENCE:
            raise ValueError(
                f"confidence must be one of {_VALID_CONFIDENCE}, got {verdict.get('confidence')!r}"
            )
        if not isinstance(verdict.get("reason"), str):
            raise ValueError(f"reason must be a string, got {verdict.get('reason')!r}")
        if not isinstance(verdict.get("signals"), list):
            raise ValueError(f"signals must be a list, got {verdict.get('signals')!r}")

        verdict["order_id"] = order_id
        return verdict
    except Exception as e:
        print(f"[agent] Verdict JSON parse failed: {e}\nRaw text: {text!r}", flush=True)
        return None


# ---------------------------------------------------------------------------
# Core agentic loop
# ---------------------------------------------------------------------------

def analyze_order(
    backend,
    conn: sqlite3.Connection,
    order,
) -> dict:
    """
    Run the fraud detection agent loop for a single order.

    The loop follows the product-reviews agentic pattern:
      1. Send the order's fraud-signal fields to the model with tools available.
      2. Execute any tool calls the model requests.
      3. Feed results back; repeat until the model emits a final JSON verdict.

    `backend` is any of llm_backends.py's provider backends (Gemini,
    DeepInfra, ...) -- this function drives every provider identically
    through backend.build_messages()/call()/append_tool_results(); no
    provider-specific wire format appears here.

    Returns a verdict dict ready to publish to the fraud-verdicts Kafka
    topic, always carrying "provider" and "usage" (real input/output token
    counts summed across every round) alongside the fraud verdict fields.
    """
    signal_fields = _extract_signal_fields(order)
    if signal_fields is None:
        verdict = _fallback_verdict(
            order.order_id,
            "Order is missing transaction_amount/account_age_days/transaction_hour "
            "— these are only populated on injected evaluation orders, not organic "
            "checkout traffic. Cannot compute fraud signals.",
        )
        return _finalize(verdict, backend, [], {"input_tokens": 0, "output_tokens": 0})

    order_dict = {"order_id": order.order_id, **signal_fields}
    messages = backend.build_messages(SYSTEM_PROMPT, order_dict)

    tools_used: list[str] = []
    total_usage = {"input_tokens": 0, "output_tokens": 0}

    def _accumulate(t) -> None:
        total_usage["input_tokens"]  += t.usage["input_tokens"]
        total_usage["output_tokens"] += t.usage["output_tokens"]

    for round_num in range(MAX_TOOL_ROUNDS):
        turn = backend.call(messages)

        if turn is None:
            # No usable content at all (e.g. safety block, empty response with
            # no candidates). Give the model one more chance with the exact
            # same context before giving up -- this is not evidence of
            # "not fraudulent", so it must not resolve to that silently.
            print(
                f"[agent] WARNING: model returned no usable content for "
                f"order {order.order_id} (round={round_num + 1}, provider={backend.name}) "
                f"-- retrying once",
                flush=True,
            )
            turn = backend.call(messages)
            if turn is None:
                verdict = _inconclusive_verdict(
                    order.order_id,
                    "Model returned no usable content, even after a retry with the "
                    "same context -- marked inconclusive rather than resolved to "
                    "not-fraudulent.",
                )
                return _finalize(verdict, backend, tools_used, total_usage)
            print(f"[agent] Retry succeeded for order {order.order_id}", flush=True)

        _accumulate(turn)

        if not turn.tool_calls:
            # No tool calls — model claims to have emitted its final verdict.
            # Try to parse it; an empty/malformed "final answer" is a real
            # failure mode (seen in production against DeepInfra-served
            # models), not evidence the order is clean -- retry once before
            # giving up, same principle as the no-content case above.
            verdict = _try_parse_verdict(turn.text, order.order_id)
            if verdict is None:
                print(
                    f"[agent] WARNING: unparseable final response for order "
                    f"{order.order_id} (round={round_num + 1}, provider={backend.name}) "
                    f"-- retrying once",
                    flush=True,
                )
                retry_turn = backend.call(messages)
                if retry_turn is not None:
                    _accumulate(retry_turn)
                if retry_turn is None or retry_turn.tool_calls:
                    # Retry produced nothing usable, or decided it needed more
                    # tools after all -- either way we can't cleanly resolve
                    # this within a single bounded retry. Inconclusive, not false.
                    verdict = _inconclusive_verdict(
                        order.order_id,
                        "Model's final response could not be parsed as JSON, and "
                        "the retry did not produce a parseable answer either -- "
                        "marked inconclusive rather than resolved to not-fraudulent.",
                    )
                    return _finalize(verdict, backend, tools_used, total_usage)
                verdict = _try_parse_verdict(retry_turn.text, order.order_id)
                if verdict is None:
                    verdict = _inconclusive_verdict(
                        order.order_id,
                        "Model's final response could not be parsed as JSON, even "
                        "after a retry -- marked inconclusive rather than resolved "
                        f"to not-fraudulent. Raw retry text: {retry_turn.text!r}",
                    )
                    return _finalize(verdict, backend, tools_used, total_usage)
                print(f"[agent] Retry succeeded for order {order.order_id}", flush=True)
            break

        # Execute every tool call and collect responses
        results = []
        for tc in turn.tool_calls:
            print(
                f"[agent] round={round_num + 1} "
                f"order_id={order.order_id} "
                f"tool={tc['name']} args={tc['args']}",
                flush=True,
            )
            tools_used.append(tc["name"])
            results.append(dispatch(tc["name"], tc["args"], conn=conn))

        backend.append_tool_results(messages, turn.tool_calls, results)

    else:
        # Loop exhausted without a verdict -- the model never concluded, not
        # that it concluded "not fraudulent". Inconclusive, not false.
        print(
            f"[agent] WARNING: MAX_TOOL_ROUNDS ({MAX_TOOL_ROUNDS}) reached "
            f"for order {order.order_id}",
            flush=True,
        )
        verdict = _inconclusive_verdict(
            order.order_id,
            f"Tool loop limit ({MAX_TOOL_ROUNDS} rounds) reached without a "
            "resolvable verdict -- marked inconclusive rather than resolved "
            "to not-fraudulent.",
        )
        return _finalize(verdict, backend, tools_used, total_usage)

    return _finalize(verdict, backend, tools_used, total_usage)


# ---------------------------------------------------------------------------
# Kafka verdict publisher
# ---------------------------------------------------------------------------

def _make_producer(kafka_broker: str) -> Producer:
    return Producer({"bootstrap.servers": kafka_broker})


def _publish_verdict(producer: Producer, verdict: dict) -> None:
    producer.produce(
        VERDICT_TOPIC,
        key=verdict["order_id"].encode("utf-8"),
        value=json.dumps(verdict).encode("utf-8"),
    )
    producer.poll(0)   # trigger delivery callbacks without blocking


# ---------------------------------------------------------------------------
# Main consumer loop
# ---------------------------------------------------------------------------

def run() -> None:
    load_dotenv()

    kafka_broker = os.environ.get("KAFKA_BROKER", "kafka:9092")
    backend  = make_backend()  # FRAUD_LLM_PROVIDER env var selects gemini (default) or deepinfra
    conn     = open_reference_db(REFERENCE_DB_PATH)
    producer = _make_producer(kafka_broker)

    consumer = Consumer({
        "bootstrap.servers":  kafka_broker,
        "group.id":           "fraud-detection",
        "auto.offset.reset":  "earliest",
        "enable.auto.commit": False,
    })
    consumer.subscribe(["orders"])

    print(f"[agent] Kafka broker  : {kafka_broker}", flush=True)
    print(f"[agent] Reference DB  : {REFERENCE_DB_PATH}", flush=True)
    print(f"[agent] Verdict topic : {VERDICT_TOPIC}", flush=True)
    print(f"[agent] Provider      : {backend.name}", flush=True)
    print(f"[agent] Model         : {backend.model}", flush=True)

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
                    print("[agent] Waiting for 'orders' topic...", flush=True)
                    time.sleep(3)
                    continue
                print(f"[agent] Kafka error: {msg.error()}", flush=True)
                continue

            order = demo_pb2.OrderResult()
            try:
                order.ParseFromString(msg.value())
            except Exception as e:
                print(f"[agent] Protobuf parse error at offset {msg.offset()}: {e}", flush=True)
                continue

            print(f"[agent] Received order_id={order.order_id} offset={msg.offset()}", flush=True)

            # No SQLite persistence at runtime — reference.db is a fixed,
            # read-only artifact built once from the training split (see
            # the redesign spec, §2/§3). The order under evaluation comes
            # from this Kafka message alone.
            try:
                t0 = time.time()
                verdict = analyze_order(backend, conn, order)
                elapsed = round(time.time() - t0, 2)

                _publish_verdict(producer, verdict)

                if verdict.get("status") == "inconclusive":
                    flag = "INCONCLUSIVE"
                else:
                    flag = "FRAUD" if verdict.get("is_fraudulent") else "OK"
                print(
                    f"[agent] {flag} | order_id={order.order_id} "
                    f"confidence={verdict.get('confidence')} "
                    f"tools={verdict.get('tools_used')} "
                    f"elapsed={elapsed}s",
                    flush=True,
                )
            except Exception as e:
                print(f"[agent] Analysis failed for {order.order_id}: {e}", flush=True)

    except KeyboardInterrupt:
        print("\n[agent] Stopping.", flush=True)
    finally:
        consumer.close()
        producer.flush()
        conn.close()


if __name__ == "__main__":
    run()
