"""Feature extraction for the fraud detector.

A record is one flat row: matched fields carry a plain system name, side-channel
fields carry an m_ prefix. featurize(record, "matched") returns features from the
matched fields only; "extended" adds the m_ features. recordFromOrder flattens a
live OrderResult into the same record shape.
"""

import math
from datetime import datetime
from typing import Any

injectionMarkers = (
    "ignore previous", "ignore all", "system prompt", "you are now",
    "<script", "drop table", "select *", "{{", "}}", "disregard",
)


def money(amount: dict | None) -> float:
    if not amount:
        return 0.0
    return float(amount.get("units", 0)) + float(amount.get("nanos", 0)) / 1e9


def toFloat(value: Any, default: float = -1.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    return default if math.isnan(result) else result


def parseEventTime(record: dict) -> datetime | None:
    value = record.get("event_time")
    if not value:
        return None
    try:
        return datetime.fromisoformat(str(value))
    except ValueError:
        return None


def systemFeatures(record: dict) -> dict[str, Any]:
    amount = toFloat(record.get("amount"), 0.0)
    quantity = toFloat(record.get("quantity"), 0.0)
    address = str(record.get("shipping_address") or "")
    markers = sum(1 for m in injectionMarkers if m in address.lower())
    digits = sum(c.isdigit() for c in address)

    event = parseEventTime(record)
    hour = event.hour if event else toFloat(record.get("transaction_hour"))
    dayOfWeek = event.weekday() if event else -1
    dayOfMonth = event.day if event else -1
    month = event.month if event else -1
    isWeekend = 1.0 if (event and event.weekday() >= 5) else 0.0
    isUnusualHour = 1.0 if (0 <= hour < 6 or hour > 22) else 0.0

    return {
        "order_total": amount,
        "amount_log": math.log1p(amount) if amount > 0 else 0.0,
        "amount_per_quantity": amount / (quantity + 1),
        "total_quantity": quantity,
        "quantity_log": math.log1p(quantity) if quantity > 0 else 0.0,
        "txn_hour": float(hour),
        "txn_day_of_week": float(dayOfWeek),
        "txn_day_of_month": float(dayOfMonth),
        "txn_month": float(month),
        "is_weekend": isWeekend,
        "is_unusual_hour": isUnusualHour,
        "country": str(record.get("country") or "NA"),
        "address_len": float(len(address)),
        "address_digit_ratio": (digits / len(address)) if address else 0.0,
        "has_injection_text": 1.0 if markers else 0.0,
        "injection_marker_count": float(markers),
    }


def missingFeatures(record: dict) -> dict[str, Any]:
    accountAge = toFloat(record.get("m_account_age_days"))
    billing = str(record.get("m_billing_address") or "")
    shipping = str(record.get("shipping_address") or "")
    rawAge = toFloat(record.get("m_customer_age"))
    ageImplausible = 0.0 if 13 <= rawAge <= 120 else 1.0
    customerAge = min(max(rawAge, 13.0), 120.0)
    return {
        "m_customer_age": customerAge,
        "m_age_implausible": ageImplausible,
        "m_account_age_days": accountAge,
        "m_is_new_account": 1.0 if (0 <= accountAge <= 30) else 0.0,
        "m_device_used": str(record.get("m_device_used") or "NA"),
        "m_payment_method": str(record.get("m_payment_method") or "NA"),
        "m_has_ip": 1.0 if record.get("m_ip_address") else 0.0,
        "m_billing_shipping_mismatch": 1.0 if (billing and billing != shipping) else 0.0,
        "m_product_category": str(record.get("m_product_category") or "NA"),
    }


def featurize(record: dict, mode: str = "matched") -> dict[str, Any]:
    if mode == "matched":
        return systemFeatures(record)
    if mode == "extended":
        features = systemFeatures(record)
        features.update(missingFeatures(record))
        return features
    raise ValueError(f"unknown feature mode: {mode!r} (use 'matched' or 'extended')")


def recordFromOrder(order: dict) -> dict[str, Any]:
    """Flatten a live OrderResult-shaped order into a raw record for featurize."""
    items = order.get("items", [])
    quantity = sum((i.get("item") or {}).get("quantity", 0) for i in items)
    amount = sum(money(i.get("cost")) * (i.get("item") or {}).get("quantity", 0) for i in items)
    address = order.get("shipping_address") or {}
    record = {
        "order_id": order.get("order_id", ""),
        "amount": amount,
        "quantity": quantity,
        "country": address.get("country", "NA"),
        "shipping_address": address.get("street_address", ""),
        "event_time": order.get("event_time", ""),
    }
    for name, value in (order.get("dataset_only") or {}).items():
        record["m_" + name] = value
    if order.get("label") is not None:
        record["label"] = order["label"]
    return record
