import json
import os
import sqlite3
import time

from confluent_kafka import Consumer, KafkaError, Producer
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

import demo_pb2
from dataprovider import DB_PATH, _derive_user_key, init_db, persist_order
from tools import TOOL_DECLARATIONS, dispatch, init_catalog_stub

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL = "gemini-2.5-flash"
MAX_TOOL_ROUNDS = 6      # hard cap on agentic loop iterations per order
VERDICT_TOPIC = "fraud-verdicts"

SYSTEM_PROMPT = """
You are a fraud detection agent for an astronomy e-commerce platform.

Your task: analyze an incoming order and determine whether it is fraudulent.

You have four tools:
- fetch_user_order_history  : past orders from the same shipping address
- get_order_velocity        : order count and spend within a rolling time window
- get_address_risk_profile  : distinct account count at a shipping address
- get_product_details       : product name, category, and price

Rules:
1. Only call tools you actually need. Stop when the evidence is sufficient.
2. You may call multiple tools in the same response when they are independent.
3. When you have reached a conclusion, respond with ONLY the JSON verdict below.
   Do not include any prose, markdown, or explanation outside the JSON object.

Required output (final response only):
{
  "is_fraudulent": <true|false>,
  "confidence": <"low"|"medium"|"high">,
  "reason": "<1-2 sentence explanation>",
  "signals": ["<observation 1>", "<observation 2>"]
}

Fraud signals to consider:
- Velocity: many orders in a short window from the same address
- Bulk purchase of high-value items (e.g. multiple professional telescopes)
- Same address associated with many distinct user accounts (reshipping hub)
- Order total disproportionately large vs. this address's prior spend history
- Product mix that only makes sense for resale, not personal use

Default to false (not fraudulent) when evidence is ambiguous.
""".strip()


# ---------------------------------------------------------------------------
# Order serialiser
# ---------------------------------------------------------------------------

def _order_to_dict(order) -> dict:
    """Produce a structured, LLM-readable dict from an OrderResult message."""
    addr = order.shipping_address
    items = [
        {
            "product_id":    item.item.product_id,
            "quantity":      item.item.quantity,
            "unit_cost_usd": round(item.cost.units + item.cost.nanos / 1e9, 2),
        }
        for item in order.items
    ]
    order_total = sum(i["unit_cost_usd"] * i["quantity"] for i in items)
    return {
        "order_id":  order.order_id,
        "user_key":  _derive_user_key(order),
        "shipping_address": {
            "street":  addr.street_address,
            "city":    addr.city,
            "state":   addr.state,
            "country": addr.country,
            "zip":     addr.zip_code,
        },
        "items":           items,
        "order_total_usd": round(order_total, 2),
        "item_count":      sum(i["quantity"] for i in items),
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
    catalog_stub,
    order,
) -> dict:
    """
    Run the fraud detection agent loop for a single order.

    The loop follows the product-reviews agentic pattern:
      1. Send order context to the model with tools available.
      2. Execute any tool calls the model requests.
      3. Feed results back; repeat until the model emits a final JSON verdict.

    Returns a verdict dict ready to publish to the fraud-verdicts Kafka topic.
    """
    order_dict = _order_to_dict(order)
    contents = [
        types.Content(
            role="user",
            parts=[types.Part(text=f"Analyze this order for fraud:\n\n{json.dumps(order_dict, indent=2)}")],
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

            result = dispatch(fc.name, args, conn=conn, catalog_stub=catalog_stub)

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

    client       = genai.Client(api_key=gemini_key)
    conn         = init_db(DB_PATH)
    catalog_stub = init_catalog_stub()
    producer     = _make_producer(kafka_broker)

    consumer = Consumer({
        "bootstrap.servers":  kafka_broker,
        "group.id":           "fraud-detection",
        "auto.offset.reset":  "earliest",
        "enable.auto.commit": False,
    })
    consumer.subscribe(["orders"])

    print(f"[agent] Kafka broker  : {kafka_broker}", flush=True)
    print(f"[agent] SQLite DB     : {DB_PATH}", flush=True)
    print(f"[agent] Catalog stub  : {'gRPC @ ' + os.environ.get('PRODUCT_CATALOG_ADDR','') if catalog_stub else 'fixture (offline)'}", flush=True)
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

            # Persist the order so history tools reflect all prior orders.
            # INSERT OR IGNORE makes this safe on Kafka replay.
            persist_order(conn, order)

            try:
                t0 = time.time()
                verdict = analyze_order(client, conn, catalog_stub, order)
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
