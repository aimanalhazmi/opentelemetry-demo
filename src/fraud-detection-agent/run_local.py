#!/usr/bin/env python3
"""
run_local.py — run the fraud detection agent on a single mock order.
No Kafka or Kubernetes required.

Usage:
    # Option 1: .env file
    echo "GEMINI_API_KEY=your-key" > .env
    python run_local.py

    # Option 2: inline
    GEMINI_API_KEY=your-key python run_local.py

    # Clean up the test DB afterwards
    rm -f fraud_test.db

Scenario:
    The mock order contains 3 professional telescopes ($452.50 each).
    Three prior orders from the same address are seeded into the DB
    (one every ~15 minutes over the last 45 minutes) so the agent has
    something to find when it calls the velocity and history tools.
    A legitimate single-telescope order would produce a clean verdict;
    this scenario is designed to be suspicious enough to exercise the
    full tool-calling loop.
"""

import json
import os
import sys
import time

# Must be set before importing dataprovider, which reads DB_PATH at module
# level from os.environ.
os.environ.setdefault("SQLITE_DB_PATH", "./fraud_test.db")
os.environ.setdefault("PRODUCT_CATALOG_ADDR", "")  # no gRPC; use fixture

from dotenv import load_dotenv

load_dotenv()

if not os.environ.get("GEMINI_API_KEY"):
    sys.exit(
        "Error: GEMINI_API_KEY is not set.\n"
        "Add it to a .env file or export it before running."
    )

from google import genai

import demo_pb2
from agent import analyze_order
from dataprovider import DB_PATH, _derive_user_key, init_db, normalize_address_field
from tools import init_catalog_stub


# ---------------------------------------------------------------------------
# Protobuf helpers
# ---------------------------------------------------------------------------

def _money(dollars: float) -> demo_pb2.Money:
    units = int(dollars)
    nanos = round((dollars - units) * 1_000_000_000)
    return demo_pb2.Money(currency_code="USD", units=units, nanos=nanos)


def _make_order(
    order_id: str,
    street: str,
    city: str,
    state: str,
    country: str,
    zip_code: str,
    items: list,          # list of (product_id: str, quantity: int, unit_price: float)
) -> demo_pb2.OrderResult:
    return demo_pb2.OrderResult(
        order_id=order_id,
        shipping_tracking_id=f"TRACK-{order_id[-8:].upper()}",
        shipping_cost=_money(15.00),
        shipping_address=demo_pb2.Address(
            street_address=street,
            city=city,
            state=state,
            country=country,
            zip_code=zip_code,
        ),
        items=[
            demo_pb2.OrderItem(
                item=demo_pb2.CartItem(product_id=pid, quantity=qty),
                cost=_money(unit_price),
            )
            for pid, qty, unit_price in items
        ],
    )


# ---------------------------------------------------------------------------
# History seeder — writes directly with explicit timestamps
# ---------------------------------------------------------------------------

def _seed_history(conn, user_key: str, street: str, city: str, country: str, zip_code: str) -> None:
    """
    Insert 3 prior orders into SQLite, spaced 15 minutes apart over the last
    45 minutes. Uses direct SQL (not persist_order) so we can control
    received_at precisely, making the velocity window realistic.
    """
    # Match the normalization persist_order applies, so get_address_risk_profile's
    # normalized lookups can find these seeded rows.
    street  = normalize_address_field(street)
    city    = normalize_address_field(city)
    country = normalize_address_field(country)
    zip_code = normalize_address_field(zip_code)

    now = int(time.time())
    seeds = [
        # (order_id,    minutes_ago, product_id,    qty, unit_cost)
        ("seed-001",   45,          "9SIQT8TOJO",  1,   452.50),
        ("seed-002",   30,          "9SIQT8TOJO",  2,   452.50),
        ("seed-003",   15,          "66VCHSJNUP",  1,   349.95),
    ]
    for order_id, minutes_ago, product_id, qty, unit_cost in seeds:
        received_at = now - minutes_ago * 60
        order_total = round(unit_cost * qty, 2)
        conn.execute(
            """
            INSERT OR IGNORE INTO orders
                (order_id, user_key, received_at,
                 shipping_street, shipping_city, shipping_state,
                 shipping_country, shipping_zip,
                 shipping_cost, order_total, item_count, raw_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                order_id, user_key, received_at,
                street, city, "", country, zip_code,
                15.0, order_total, qty, "{}",
            ),
        )
        conn.execute(
            """
            INSERT OR IGNORE INTO order_items (order_id, product_id, quantity, item_cost)
            VALUES (?, ?, ?, ?)
            """,
            (order_id, product_id, qty, unit_cost),
        )
    conn.commit()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    # --- Build the mock order ---
    STREET   = "742 Evergreen Terrace"
    CITY     = "Springfield"
    STATE    = "IL"
    COUNTRY  = "US"
    ZIP      = "62701"

    mock_order = _make_order(
        order_id="test-fraud-001",
        street=STREET,
        city=CITY,
        state=STATE,
        country=COUNTRY,
        zip_code=ZIP,
        items=[
            # Optical Telescope Pro × 3 — high-value bulk purchase
            ("9SIQT8TOJO", 3, 452.50),
        ],
    )

    user_key    = _derive_user_key(mock_order)
    order_total = 3 * 452.50

    print("=" * 60)
    print("FRAUD DETECTION AGENT — LOCAL TEST RUN")
    print("=" * 60)
    print(f"  Order ID    : {mock_order.order_id}")
    print(f"  User key    : {user_key}")
    print(f"  Ship to     : {STREET}, {CITY}, {STATE}, {COUNTRY} {ZIP}")
    print(f"  Items       : Optical Telescope Pro (9SIQT8TOJO) × 3")
    print(f"  Unit price  : $452.50")
    print(f"  Order total : ${order_total:,.2f}")
    print(f"  SQLite DB   : {DB_PATH}")
    print("=" * 60)

    # --- Set up DB and seed history ---
    conn = init_db(DB_PATH)
    _seed_history(conn, user_key, STREET, CITY, COUNTRY, ZIP)

    seeded = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(order_total), 0) FROM orders WHERE user_key = ?",
        (user_key,),
    ).fetchone()
    print(f"\n[setup] DB ready — {seeded[0]} prior orders seeded "
          f"(${seeded[1]:,.2f} total spend from this address)\n")

    # --- Run the agent ---
    catalog_stub = init_catalog_stub()   # None — no gRPC addr set, uses fixture
    client       = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

    print("[agent] Starting analysis...\n")
    t0      = time.time()
    verdict = analyze_order(client, conn, catalog_stub, mock_order)
    elapsed = round(time.time() - t0, 2)

    conn.close()

    # --- Print verdict ---
    print("\n" + "=" * 60)
    print("VERDICT")
    print("=" * 60)
    print(json.dumps(verdict, indent=2))
    print(f"\nTotal elapsed: {elapsed}s")
    print("=" * 60)

    if verdict.get("is_fraudulent"):
        print("\nResult: FRAUD DETECTED")
    else:
        print("\nResult: ORDER CLEARED")


if __name__ == "__main__":
    main()
