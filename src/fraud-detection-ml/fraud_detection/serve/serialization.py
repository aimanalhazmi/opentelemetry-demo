"""Map a benchmark record to and from a Kafka message.

A record is split across the message the same way the live system produces it:
proto value (matched fields), record timestamp (event_time), and headers
(dataset_only + label). These functions are pure, so the round-trip is testable
without a broker.
"""

import json
from datetime import datetime, timezone
from typing import Any

from fraud_detection.features import recordFromOrder
from fraud_detection.proto import demo_pb2 as pb

sideChannelHeader = "dataset_only"
labelHeader = "label"


def toMoney(value: float) -> dict:
    units = int(value)
    return {"currency_code": "USD", "units": units,
            "nanos": int(round((value - units) * 1e9))}


def moneyToPb(m: dict | None) -> pb.Money:
    m = m or {}
    return pb.Money(currency_code=m.get("currency_code", "USD"),
                    units=int(m.get("units", 0)), nanos=int(m.get("nanos", 0)))


def moneyToDict(m: pb.Money) -> dict:
    return {"currency_code": m.currency_code, "units": m.units, "nanos": m.nanos}


def addressToPb(a: dict | None) -> pb.Address:
    a = a or {}
    return pb.Address(street_address=a.get("street_address", ""), city=a.get("city", ""),
                      state=a.get("state", ""), country=a.get("country", ""),
                      zip_code=a.get("zip_code", ""))


def addressToDict(a: pb.Address) -> dict:
    return {"street_address": a.street_address, "city": a.city, "state": a.state,
            "country": a.country, "zip_code": a.zip_code}


def recordToOrder(record: dict) -> pb.OrderResult:
    amount = float(record.get("amount") or 0)
    quantity = int(float(record.get("quantity") or 1))
    unit = amount / max(quantity, 1)
    return pb.OrderResult(
        order_id=record.get("order_id", ""),
        shipping_address=addressToPb({
            "street_address": record.get("shipping_address", ""),
            "country": record.get("country", ""),
        }),
        items=[pb.OrderItem(
            item=pb.CartItem(product_id="NA", quantity=quantity),
            cost=moneyToPb(toMoney(unit)),
        )],
    )


def eventTimeToMillis(record: dict) -> int | None:
    value = record.get("event_time")
    if not value:
        return None
    dt = datetime.fromisoformat(str(value)).replace(tzinfo=timezone.utc)
    return int(dt.timestamp() * 1000)


def sideChannelHeaders(record: dict) -> list[tuple[str, bytes]]:
    extra = {k[2:]: v for k, v in record.items() if k.startswith("m_")}
    headers = [(sideChannelHeader, json.dumps(extra).encode("utf-8"))]
    if record.get("label") is not None:
        headers.append((labelHeader, str(record["label"]).encode("utf-8")))
    return headers


def orderToDict(order: pb.OrderResult) -> dict:
    return {
        "order_id": order.order_id,
        "shipping_tracking_id": order.shipping_tracking_id,
        "shipping_cost": moneyToDict(order.shipping_cost),
        "shipping_address": addressToDict(order.shipping_address),
        "items": [
            {"item": {"product_id": it.item.product_id, "quantity": it.item.quantity},
             "cost": moneyToDict(it.cost)}
            for it in order.items
        ],
    }


def millisToEventTime(timestampMs: int | None) -> str | None:
    if timestampMs is None:
        return None
    return datetime.fromtimestamp(timestampMs / 1000, tz=timezone.utc).isoformat()


def rebuildRecord(value: bytes, headers: dict | None = None,
                  timestampMs: int | None = None) -> dict[str, Any]:
    headers = headers or {}
    order = orderToDict(pb.OrderResult.FromString(value))

    eventTime = millisToEventTime(timestampMs)
    if eventTime is not None:
        order["event_time"] = eventTime

    blob = headers.get(sideChannelHeader)
    order["dataset_only"] = json.loads(blob.decode("utf-8")) if blob else {}

    label = headers.get(labelHeader)
    if label is not None:
        order["label"] = label.decode("utf-8")
    return recordFromOrder(order)
