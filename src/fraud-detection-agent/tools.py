import json
import os
import sqlite3
import time
from typing import Optional

from google.genai import types

import demo_pb2
from dataprovider import normalize_address_field

# ---------------------------------------------------------------------------
# Optional gRPC for product catalog
# demo_pb2_grpc.py must be copied from src/product-reviews/ (or regenerated).
# If absent or mismatched, get_product_details falls back to the fixture below.
# ---------------------------------------------------------------------------
try:
    import grpc
    import demo_pb2_grpc
    _GRPC_AVAILABLE = True
except Exception:
    _GRPC_AVAILABLE = False

CATALOG_ADDR = os.environ.get("PRODUCT_CATALOG_ADDR", "")

# ---------------------------------------------------------------------------
# Static product fixture
# Used when the gRPC catalog is unreachable (offline eval, cold start, etc.).
# Product IDs and prices match the OTel Astronomy Shop seed data.
# Verify/extend against src/product-catalog/ if the catalog data changes.
# ---------------------------------------------------------------------------
_PRODUCT_FIXTURE: dict[str, dict] = {
    "0PUK6V6EV0": {"name": "National Park Foundation Exploration Kit", "categories": ["camping", "accessories"], "price_usd": 42.42},
    "1YMWWN1N4O": {"name": "Roof Binoculars",                          "categories": ["binoculars"],              "price_usd": 129.99},
    "2ZYFJ3GM2N": {"name": "Film Camera",                              "categories": ["photography"],             "price_usd": 299.99},
    "66VCHSJNUP": {"name": "Starsense Explorer Refractor",             "categories": ["telescopes"],              "price_usd": 349.95},
    "6E92ZMYYFZ": {"name": "Solar Scope",                              "categories": ["telescopes"],              "price_usd": 88.50},
    "9SIQT8TOJO": {"name": "Optical Telescope Pro",                    "categories": ["telescopes"],              "price_usd": 452.50},
    "L9ECAV7KIM": {"name": "Lens Cleaner Kit",                         "categories": ["accessories"],             "price_usd": 11.99},
    "LS4PSXUNUM": {"name": "Starship Explorer",                        "categories": ["accessories"],             "price_usd": 54.85},
    "OLJCESPC7Z": {"name": "Almanya Solar System Model",               "categories": ["education"],               "price_usd": 79.95},
    "HQTGWGPNH4": {"name": "Orion Nebula Reflector Telescope",         "categories": ["telescopes"],              "price_usd": 1350.00},
}


# ---------------------------------------------------------------------------
# gRPC catalog stub factory
# ---------------------------------------------------------------------------

def init_catalog_stub():
    """Return a ProductCatalogServiceStub, or None if gRPC is unavailable."""
    if not _GRPC_AVAILABLE or not CATALOG_ADDR:
        return None
    try:
        channel = grpc.insecure_channel(CATALOG_ADDR)
        return demo_pb2_grpc.ProductCatalogServiceStub(channel)
    except Exception as e:
        print(f"[tools] Failed to init catalog gRPC stub: {e}", flush=True)
        return None


# ---------------------------------------------------------------------------
# Tool 1: fetch_user_order_history
# ---------------------------------------------------------------------------

def fetch_user_order_history(
    conn: sqlite3.Connection,
    user_key: str,
    limit: int = 10,
) -> dict:
    """
    Return the most recent orders placed by this user (keyed on shipping address).
    Includes per-order item breakdown for product/quantity analysis.
    """
    limit = max(1, min(int(limit), 25))   # clamp to [1, 25]; SQLite treats a
                                           # negative LIMIT as "no limit", so a
                                           # floor is required, not just a cap
    rows = conn.execute(
        """
        SELECT order_id, received_at, shipping_city, shipping_country,
               order_total, item_count
        FROM   orders
        WHERE  user_key = ?
        ORDER  BY received_at DESC
        LIMIT  ?
        """,
        (user_key, limit),
    ).fetchall()

    if not rows:
        return {"status": "ok", "order_count": 0, "orders": []}

    orders = []
    for order_id, received_at, city, country, total, count in rows:
        items = conn.execute(
            "SELECT product_id, quantity, item_cost FROM order_items WHERE order_id = ?",
            (order_id,),
        ).fetchall()
        orders.append({
            "order_id":             order_id,
            "received_at_epoch":    received_at,
            "shipping_destination": f"{city}, {country}",
            "order_total_usd":      round(total or 0.0, 2),
            "item_count":           count,
            "items": [
                {
                    "product_id":   p,
                    "quantity":     q,
                    "unit_cost_usd": round(c or 0.0, 2),
                }
                for p, q, c in items
            ],
        })

    return {"status": "ok", "order_count": len(orders), "orders": orders}


# ---------------------------------------------------------------------------
# Tool 2: get_order_velocity
# ---------------------------------------------------------------------------

def get_order_velocity(
    conn: sqlite3.Connection,
    user_key: str,
    time_window_minutes: int = 60,
) -> dict:
    """
    Return order count and total spend from this user within a rolling window.
    Detects rapid bursts characteristic of automated or coordinated fraud.
    """
    since = int(time.time()) - int(time_window_minutes) * 60
    row = conn.execute(
        """
        SELECT COUNT(*),
               COALESCE(SUM(order_total), 0),
               MIN(received_at),
               MAX(received_at)
        FROM   orders
        WHERE  user_key = ? AND received_at >= ?
        """,
        (user_key, since),
    ).fetchone()

    count, total_spend, first_at, last_at = row
    return {
        "status":              "ok",
        "time_window_minutes": time_window_minutes,
        "order_count":         count or 0,
        "total_spend_usd":     round(total_spend or 0.0, 2),
        "first_order_epoch":   first_at,
        "last_order_epoch":    last_at,
    }


# ---------------------------------------------------------------------------
# Tool 3: get_address_risk_profile
# ---------------------------------------------------------------------------

def get_address_risk_profile(
    conn: sqlite3.Connection,
    city: str,
    country: str,
    street: Optional[str] = None,
) -> dict:
    """
    Return how many distinct user keys and total orders are linked to this address.
    A high distinct-user count relative to order count signals a reshipping hub.
    """
    norm_city    = normalize_address_field(city)
    norm_country = normalize_address_field(country)
    norm_street  = normalize_address_field(street) if street else None

    if norm_street:
        row = conn.execute(
            """
            SELECT COUNT(DISTINCT user_key),
                   COUNT(*),
                   COALESCE(SUM(order_total), 0),
                   MIN(received_at),
                   MAX(received_at)
            FROM   orders
            WHERE  shipping_city = ?
              AND  shipping_country = ?
              AND  shipping_street  = ?
            """,
            (norm_city, norm_country, norm_street),
        ).fetchone()
    else:
        row = conn.execute(
            """
            SELECT COUNT(DISTINCT user_key),
                   COUNT(*),
                   COALESCE(SUM(order_total), 0),
                   MIN(received_at),
                   MAX(received_at)
            FROM   orders
            WHERE  shipping_city    = ?
              AND  shipping_country = ?
            """,
            (norm_city, norm_country),
        ).fetchone()

    distinct_users, total_orders, total_spend, first_at, last_at = row
    return {
        "status":             "ok",
        "city":               city,
        "country":            country,
        "distinct_user_keys": distinct_users or 0,
        "total_orders":       total_orders or 0,
        "total_spend_usd":    round(total_spend or 0.0, 2),
        "first_seen_epoch":   first_at,
        "last_seen_epoch":    last_at,
    }


# ---------------------------------------------------------------------------
# Tool 4: get_product_details
# ---------------------------------------------------------------------------

def get_product_details(product_id: str, catalog_stub=None) -> dict:
    """
    Return product name, categories, and price.
    Prefers the live gRPC catalog; falls back to the static fixture.
    """
    if catalog_stub is not None:
        try:
            product = catalog_stub.GetProduct(demo_pb2.GetProductRequest(id=product_id))
            return {
                "status":     "ok",
                "source":     "catalog",
                "product_id": product_id,
                "name":       product.name,
                "categories": list(product.categories),
                "price_usd":  round(
                    product.price_usd.units + product.price_usd.nanos / 1e9, 2
                ),
            }
        except Exception as e:
            print(
                f"[tools] gRPC catalog failed for {product_id}: {e} — using fixture.",
                flush=True,
            )

    entry = _PRODUCT_FIXTURE.get(product_id)
    if entry:
        return {"status": "ok", "source": "fixture", "product_id": product_id, **entry}

    return {
        "status":     "error",
        "product_id": product_id,
        "error":      "Product not found in catalog or fixture.",
    }


# ---------------------------------------------------------------------------
# Dispatcher — called by the agent loop
# ---------------------------------------------------------------------------

def dispatch(
    name: str,
    args: dict,
    *,
    conn: sqlite3.Connection,
    catalog_stub,
) -> dict:
    """
    Route a tool call by name to the correct implementation.

    Any exception raised by a tool (bad args from the model, a transient
    SQLite/gRPC error, etc.) is caught here and turned into a structured
    error response instead of propagating — a single failed tool call
    should not abort the rest of the agentic loop for this order.
    """
    try:
        if name == "fetch_user_order_history":
            return fetch_user_order_history(conn, **args)
        if name == "get_order_velocity":
            return get_order_velocity(conn, **args)
        if name == "get_address_risk_profile":
            return get_address_risk_profile(conn, **args)
        if name == "get_product_details":
            return get_product_details(catalog_stub=catalog_stub, **args)
        return {"status": "error", "error": f"Unknown tool: {name}"}
    except Exception as e:
        print(
            f"[tools] Tool '{name}' raised {type(e).__name__}: {e} (args={args})",
            flush=True,
        )
        return {"status": "error", "error": f"Tool '{name}' failed: {e}"}


# ---------------------------------------------------------------------------
# Gemini tool declarations
# ---------------------------------------------------------------------------

TOOL_DECLARATIONS = types.Tool(function_declarations=[
    types.FunctionDeclaration(
        name="fetch_user_order_history",
        description=(
            "Returns the most recent N orders shipped to the same address as the current order. "
            "Shows past order amounts, product mixes, and destinations. "
            "Call this when you need to understand the buyer's historical purchasing pattern."
        ),
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "user_key": types.Schema(
                    type=types.Type.STRING,
                    description="The user_key from the current order being analyzed.",
                ),
                "limit": types.Schema(
                    type=types.Type.INTEGER,
                    description="Number of past orders to return (default 10, max 25).",
                ),
            },
            required=["user_key"],
        ),
    ),
    types.FunctionDeclaration(
        name="get_order_velocity",
        description=(
            "Returns the count of orders and total spend from this user_key within a rolling time window. "
            "Use this to detect rapid order bursts. "
            "Call with a shorter window (e.g. 15 min) to spot bots, "
            "or a longer window (e.g. 1440 min) for daily patterns."
        ),
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "user_key": types.Schema(
                    type=types.Type.STRING,
                    description="The user_key from the current order being analyzed.",
                ),
                "time_window_minutes": types.Schema(
                    type=types.Type.INTEGER,
                    description="How far back to look, in minutes (default 60).",
                ),
            },
            required=["user_key"],
        ),
    ),
    types.FunctionDeclaration(
        name="get_address_risk_profile",
        description=(
            "Returns the number of distinct user keys and total orders associated with a shipping address. "
            "A high ratio of distinct users to orders is a reshipping-hub indicator. "
            "Pass 'street' for a tighter match, or omit it to profile the whole city."
        ),
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "city": types.Schema(
                    type=types.Type.STRING,
                    description="City from the shipping address.",
                ),
                "country": types.Schema(
                    type=types.Type.STRING,
                    description="Country from the shipping address.",
                ),
                "street": types.Schema(
                    type=types.Type.STRING,
                    description="Street address for a precise match (optional).",
                ),
            },
            required=["city", "country"],
        ),
    ),
    types.FunctionDeclaration(
        name="get_product_details",
        description=(
            "Returns the name, category, and price of a product by ID. "
            "Use this to assess whether ordered items are high-value or in categories "
            "typically targeted for resale fraud (e.g. professional telescopes)."
        ),
        parameters=types.Schema(
            type=types.Type.OBJECT,
            properties={
                "product_id": types.Schema(
                    type=types.Type.STRING,
                    description="The product_id from an item in the order.",
                ),
            },
            required=["product_id"],
        ),
    ),
])
