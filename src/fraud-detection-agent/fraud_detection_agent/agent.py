import json
import os
import sqlite3
import time

from confluent_kafka import Consumer, KafkaError, Producer
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from fraud_detection_agent import demo_pb2
from fraud_detection_agent.tools import TOOL_DECLARATIONS, dispatch, open_reference_db

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL = "gemini-2.5-flash"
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


# ---------------------------------------------------------------------------
# Gemini helpers
# ---------------------------------------------------------------------------

def _call_gemini(client: genai.Client, contents: list, config) -> types.GenerateContentResponse:
    """Call Gemini with exponential backoff on 503 overload errors."""
    max_retries = 4
    for attempt in range(max_retries):
        try:
            return client.models.generate_content(
                model=MODEL,
                contents=contents,
                config=config,
            )
        except errors.ServerError:
            if attempt == max_retries - 1:
                raise
            wait = 2 ** attempt
            print(f"[agent] Gemini 503 — retrying in {wait}s (attempt {attempt + 1})", flush=True)
            time.sleep(wait)


def _safe_candidate_content(response: types.GenerateContentResponse):
    """
    Return the first candidate's Content, or None if the response has no
    usable content (e.g. safety-blocked, recitation-blocked, or an otherwise
    empty finish with no candidates/parts).
    """
    if not response.candidates:
        return None
    content = response.candidates[0].content
    if content is None or not content.parts:
        return None
    return content


def _extract_text(content: types.Content) -> str:
    """Pull all text parts from a Content object into a single string."""
    return "".join(p.text for p in content.parts if p.text)


def _fallback_verdict(order_id: str, reason: str) -> dict:
    """Safe default verdict used whenever the agent cannot produce a real one."""
    return {
        "order_id":      order_id,
        "is_fraudulent": False,
        "confidence":    "low",
        "reason":        reason,
        "signals":       [],
    }


_VALID_CONFIDENCE = {"low", "medium", "high"}


def _parse_verdict(text: str, order_id: str) -> dict:
    """Extract and validate the JSON verdict from the model's final text response."""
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
        return _fallback_verdict(order_id, f"Verdict could not be parsed from model output: {e}")


# ---------------------------------------------------------------------------
# Core agentic loop
# ---------------------------------------------------------------------------

def analyze_order(
    client: genai.Client,
    conn: sqlite3.Connection,
    order,
) -> dict:
    """
    Run the fraud detection agent loop for a single order.

    The loop follows the product-reviews agentic pattern:
      1. Send the order's fraud-signal fields to the model with tools available.
      2. Execute any tool calls the model requests.
      3. Feed results back; repeat until the model emits a final JSON verdict.

    Returns a verdict dict ready to publish to the fraud-verdicts Kafka topic.
    """
    signal_fields = _extract_signal_fields(order)
    if signal_fields is None:
        verdict = _fallback_verdict(
            order.order_id,
            "Order is missing transaction_amount/account_age_days/transaction_hour "
            "— these are only populated on injected evaluation orders, not organic "
            "checkout traffic. Cannot compute fraud signals.",
        )
        verdict["tools_used"]  = []
        verdict["analyzed_at"] = int(time.time())
        return verdict

    order_dict = {"order_id": order.order_id, **signal_fields}
    contents = [
        types.Content(
            role="user",
            parts=[types.Part(text=f"Analyze this transaction for fraud:\n\n{json.dumps(order_dict, indent=2)}")],
        )
    ]

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        tools=[TOOL_DECLARATIONS],
        temperature=0.0,
    )

    tools_used: list[str] = []

    for round_num in range(MAX_TOOL_ROUNDS):
        response = _call_gemini(client, contents, config)

        content = _safe_candidate_content(response)
        if content is None:
            finish_reason = (
                response.candidates[0].finish_reason
                if response.candidates else "NO_CANDIDATES"
            )
            print(
                f"[agent] WARNING: model returned no usable content for "
                f"order {order.order_id} (round={round_num + 1}, "
                f"finish_reason={finish_reason})",
                flush=True,
            )
            verdict = _fallback_verdict(
                order.order_id,
                "Analysis incomplete: model returned no usable content.",
            )
            verdict["tools_used"]  = list(dict.fromkeys(tools_used))
            verdict["analyzed_at"] = int(time.time())
            return verdict

        # Append the model's turn to the conversation history
        contents.append(content)

        # Collect function calls from this turn (Gemini may batch several)
        function_calls = [p.function_call for p in content.parts if p.function_call]

        if not function_calls:
            # No tool calls — model has emitted its final verdict
            break

        # Execute every tool call and collect responses
        response_parts = []
        for fc in function_calls:
            args = dict(fc.args)
            print(
                f"[agent] round={round_num + 1} "
                f"order_id={order.order_id} "
                f"tool={fc.name} args={args}",
                flush=True,
            )
            tools_used.append(fc.name)

            result = dispatch(fc.name, args, conn=conn)

            response_parts.append(
                types.Part(
                    function_response=types.FunctionResponse(
                        name=fc.name,
                        response=result,
                    )
                )
            )

        contents.append(types.Content(role="user", parts=response_parts))

    else:
        # Loop exhausted without a verdict — return a safe fallback
        print(
            f"[agent] WARNING: MAX_TOOL_ROUNDS ({MAX_TOOL_ROUNDS}) reached "
            f"for order {order.order_id}",
            flush=True,
        )
        return {
            "order_id":      order.order_id,
            "is_fraudulent": False,
            "confidence":    "low",
            "reason":        "Analysis incomplete: tool loop limit reached.",
            "signals":       [],
            "tools_used":    tools_used,
            "analyzed_at":   int(time.time()),
        }

    verdict = _parse_verdict(_extract_text(content), order.order_id)
    # Deduplicate tool names while preserving call order
    verdict["tools_used"]  = list(dict.fromkeys(tools_used))
    verdict["analyzed_at"] = int(time.time())
    return verdict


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
    gemini_key   = os.environ.get("GEMINI_API_KEY")
    if not gemini_key:
        raise RuntimeError("GEMINI_API_KEY environment variable is not set")

    client   = genai.Client(api_key=gemini_key)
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
    print(f"[agent] Model         : {MODEL}", flush=True)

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
                verdict = analyze_order(client, conn, order)
                elapsed = round(time.time() - t0, 2)

                _publish_verdict(producer, verdict)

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
