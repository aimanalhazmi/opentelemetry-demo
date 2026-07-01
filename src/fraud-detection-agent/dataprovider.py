import sys
import os
import time
import sqlite3
import hashlib
from confluent_kafka import Consumer, KafkaError
from google.protobuf.json_format import MessageToJson

try:
    import demo_pb2
except ImportError:
    print("Error: Could not import demo_pb2.py.", flush=True)
    print("Please run the 'python -m grpc_tools.protoc...' command first!", flush=True)
    sys.exit(1)

DB_PATH = os.environ.get("SQLITE_DB_PATH", "/data/orders.db")


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

_SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS orders (
    order_id            TEXT    PRIMARY KEY,
    -- user_key holds the real user_id once OrderResult.user_id (field 6) is
    -- added to the proto and populated by the checkout service.
    -- Until then it is a SHA-256 prefix of the normalised shipping address,
    -- which groups orders by destination rather than by account.
    -- TODO: replace address-hash fallback once proto field is available.
    user_key            TEXT    NOT NULL,
    received_at         INTEGER NOT NULL,   -- unix epoch seconds (UTC)
    shipping_street     TEXT,
    shipping_city       TEXT,
    shipping_state      TEXT,
    shipping_country    TEXT,
    shipping_zip        TEXT,
    shipping_cost       REAL,               -- converted to float (major units)
    order_total         REAL,               -- sum of item_cost * quantity
    item_count          INTEGER,            -- total units ordered
    raw_json            TEXT                -- full OrderResult for ad-hoc queries
);

CREATE TABLE IF NOT EXISTS order_items (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id    TEXT    NOT NULL REFERENCES orders(order_id),
    product_id  TEXT    NOT NULL,
    quantity    INTEGER NOT NULL,
    item_cost   REAL                        -- cost per unit in major currency units
);

-- Indexes supporting the three SQLite-backed agent tools:
--   fetch_user_order_history  → filter by user_key, sort by received_at
--   get_order_velocity        → filter by user_key + received_at range
--   get_address_risk_profile  → filter by city + country
CREATE INDEX IF NOT EXISTS idx_orders_user_key
    ON orders(user_key, received_at);

CREATE INDEX IF NOT EXISTS idx_orders_address
    ON orders(shipping_city, shipping_country, received_at);

CREATE INDEX IF NOT EXISTS idx_order_items_order_id
    ON order_items(order_id);
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _money_to_float(money) -> float:
    """Convert a Money protobuf message to a float (major currency units)."""
    if money is None:
        return 0.0
    return money.units + money.nanos / 1_000_000_000.0


def normalize_address_field(value: str) -> str:
    """
    Normalize a free-text address component for matching/hashing.

    Trims surrounding whitespace and casefolds so that trivial formatting
    differences (case, leading/trailing spaces) don't fragment what is
    really the same address across orders and tool calls. Used consistently
    wherever address components are stored or matched against.
    """
    return (value or "").strip().casefold()


def _derive_user_key(order) -> str:
    """
    Return a stable user identifier for this order.

    Preference order:
      1. order.user_id  — available once OrderResult.user_id (proto field 6)
                          is added and the checkout service populates it.
      2. SHA-256 prefix of the normalised shipping address — used as a
         best-effort proxy until the proto change lands.

    The address hash incorrectly merges distinct users at the same shipping
    destination, but it is good enough for velocity and address-risk signals
    during the evaluation phase.
    """
    # Proto field not yet defined; getattr guards against AttributeError.
    user_id = getattr(order, "user_id", "").strip()
    if user_id:
        return user_id

    addr = order.shipping_address
    raw = "|".join([
        normalize_address_field(addr.street_address),
        normalize_address_field(addr.city),
        normalize_address_field(addr.zip_code),
        normalize_address_field(addr.country),
    ])
    return "addr:" + hashlib.sha256(raw.encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Database initialisation
# ---------------------------------------------------------------------------

def init_db(db_path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path, check_same_thread=False)
    conn.executescript(_SCHEMA)
    conn.commit()
    return conn


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def persist_order(conn: sqlite3.Connection, order) -> bool:
    """
    Insert an OrderResult into SQLite.

    Returns True if the row was inserted, False if it was already present
    (INSERT OR IGNORE behaviour — safe to call on replay from Kafka offset 0).
    """
    user_key     = _derive_user_key(order)
    addr         = order.shipping_address
    shipping_cost = _money_to_float(order.shipping_cost)
    # OrderItem.cost is the line-item cost (per unit); quantity lives on the
    # nested CartItem (item.item.quantity).
    order_total  = sum(
        _money_to_float(item.cost) * item.item.quantity for item in order.items
    )
    item_count   = sum(item.item.quantity for item in order.items)
    raw_json     = MessageToJson(order, preserving_proto_field_name=True)
    received_at  = int(time.time())

    try:
        with conn:
            cursor = conn.execute(
                """
                INSERT OR IGNORE INTO orders
                    (order_id, user_key, received_at,
                     shipping_street, shipping_city, shipping_state,
                     shipping_country, shipping_zip,
                     shipping_cost, order_total, item_count, raw_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order.order_id, user_key, received_at,
                    normalize_address_field(addr.street_address),
                    normalize_address_field(addr.city),
                    addr.state,
                    normalize_address_field(addr.country),
                    normalize_address_field(addr.zip_code),
                    shipping_cost, order_total, item_count, raw_json,
                ),
            )
            if cursor.rowcount == 0:
                # Already present — skip items too.
                return False

            for item in order.items:
                conn.execute(
                    """
                    INSERT INTO order_items (order_id, product_id, quantity, item_cost)
                    VALUES (?, ?, ?, ?)
                    """,
                    (order.order_id, item.item.product_id, item.item.quantity,
                     _money_to_float(item.cost)),
                )
        return True

    except sqlite3.Error as e:
        print(f"[dataprovider] SQLite error for order {order.order_id}: {e}", flush=True)
        return False


# ---------------------------------------------------------------------------
# Kafka consumer loop
# ---------------------------------------------------------------------------

def fetch_all_orders():
    kafka_broker = os.environ.get("KAFKA_BROKER", "kafka:9092")
    conf = {
        "bootstrap.servers": kafka_broker,
        "group.id": "order-history-reader",
        "auto.offset.reset": "earliest",   # replay full history on cold start
        "enable.auto.commit": False,        # we don't need at-least-once guarantees
                                            # here; INSERT OR IGNORE handles duplicates
    }
    consumer = Consumer(conf)
    consumer.subscribe(["orders"])

    conn = init_db(DB_PATH)
    print(f"[dataprovider] Kafka broker  : {kafka_broker}", flush=True)
    print(f"[dataprovider] SQLite DB path: {DB_PATH}", flush=True)

    try:
        while True:
            msg = consumer.poll(timeout=1.0)

            if msg is None:
                continue

            if msg.error():
                code = msg.error().code()
                if code == KafkaError._PARTITION_EOF:
                    continue
                elif code == KafkaError.UNKNOWN_TOPIC_OR_PART:
                    print("[dataprovider] Waiting for 'orders' topic...", flush=True)
                    time.sleep(3)
                    continue
                else:
                    print(f"[dataprovider] Kafka error: {msg.error()}", flush=True)
                    continue

            raw_bytes = msg.value()
            order_result = demo_pb2.OrderResult()

            try:
                order_result.ParseFromString(raw_bytes)
                inserted = persist_order(conn, order_result)

                status = "PERSISTED" if inserted else "DUPLICATE — skipped"
                print(
                    f"[dataprovider] offset={msg.offset()} "
                    f"order_id={order_result.order_id} [{status}]",
                    flush=True,
                )

            except Exception as e:
                print(
                    f"[dataprovider] Failed to process offset {msg.offset()}: {e}",
                    flush=True,
                )

    except KeyboardInterrupt:
        print("\n[dataprovider] Stopping.", flush=True)
    finally:
        consumer.close()
        conn.close()


if __name__ == "__main__":
    fetch_all_orders()
