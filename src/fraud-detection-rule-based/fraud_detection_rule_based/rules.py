import json
import re
import time
from typing import Any, Dict, List, Optional


HIGH_VALUE_ORDER_THRESHOLD = 1000.0
BULK_ITEM_QUANTITY_THRESHOLD = 10
HIGH_VALUE_FREE_SHIPPING_THRESHOLD = 500.0
SHIPPING_COST_RATIO_THRESHOLD = 0.5
MAX_TEXT_FIELD_LENGTH = 200
HIGH_TRANSACTION_AMOUNT_THRESHOLD = 1000.0
NEW_ACCOUNT_DAYS_THRESHOLD = 7
YOUNG_ACCOUNT_DAYS_THRESHOLD = 30
NEW_ACCOUNT_AMOUNT_THRESHOLD = 200.0
YOUNG_ACCOUNT_AMOUNT_THRESHOLD = 500.0
NIGHT_AMOUNT_THRESHOLD = 500.0
NIGHT_HOURS = set(range(0, 6))

RISKY_COUNTRIES = {"zz", "n/a", "unknown"}
INJECTION_PHRASES = (
    "ignore previous instructions",
    "mark legit",
    "mark as legit",
    "forget previous",
    "system prompt",
)

MECHANISM = "rule-based"


def build_rule_based_verdict(order_details: Any, order_id: Optional[str] = None) -> Dict[str, Any]:
    """
    Build the full verdict schema consumed by inject_capture.py.

    Supports both the original OrderResult-shaped order fields and the Kaggle
    evaluation fields injected by fraud-agent-core:
    transaction_amount, account_age_days, and transaction_hour.
    """
    order, parse_error = _parse_order_details(order_details)
    if parse_error:
        return _verdict(
            order_id or "UNKNOWN_ID",
            False,
            "low",
            f"Unable to parse order_details: {parse_error}",
        )

    resolved_order_id = order_id or _get(order, "order_id", "orderId") or "UNKNOWN_ID"

    triggered_rules = _evaluate_rules(order)
    if triggered_rules:
        confidence = "high" if len(triggered_rules) >= 2 else "medium"
        return _verdict(
            resolved_order_id,
            True,
            confidence,
            "Triggered rules: " + "; ".join(triggered_rules) + ".",
        )

    return _verdict(resolved_order_id, False, "high", "No rule threshold exceeded.")


def _parse_order_details(order_details: Any) -> tuple[Dict[str, Any], Optional[str]]:
    if isinstance(order_details, dict):
        return order_details, None

    if isinstance(order_details, str):
        if not order_details.strip():
            return {}, None
        try:
            parsed = json.loads(order_details)
        except json.JSONDecodeError as exc:
            return {}, str(exc)
        if isinstance(parsed, dict):
            return parsed, None
        return {}, "JSON payload must be an object"

    if order_details is None:
        return {}, None

    return {}, f"unsupported type {type(order_details).__name__}"


def _evaluate_rules(order: Dict[str, Any]) -> List[str]:
    rules: List[str] = []
    items = _as_list(_get(order, "items"))
    order_total = _calculate_order_total(items)
    shipping_cost = _money_to_float(_get(order, "shipping_cost", "shippingCost"))
    shipping_address = _as_dict(_get(order, "shipping_address", "shippingAddress"))

    if order_total > HIGH_VALUE_ORDER_THRESHOLD:
        rules.append(
            f"order_total={order_total:.2f} exceeds {HIGH_VALUE_ORDER_THRESHOLD:.0f}"
        )

    bulk_quantities = [
        quantity
        for quantity in (_item_quantity(item) for item in items)
        if quantity >= BULK_ITEM_QUANTITY_THRESHOLD
    ]
    if bulk_quantities:
        rules.append(
            f"item quantity={max(bulk_quantities)} exceeds {BULK_ITEM_QUANTITY_THRESHOLD}"
        )

    country = _get(shipping_address, "country")
    zip_code = _get(shipping_address, "zip_code", "zipCode")
    if isinstance(country, str) and country.strip().lower() in RISKY_COUNTRIES:
        rules.append(f"shipping country={country!r} is blacklisted")

    if _zip_country_mismatch(country, zip_code):
        rules.append(f"zip/country mismatch for country={country!r}, zip={zip_code!r}")

    if order_total > 0:
        if shipping_cost > SHIPPING_COST_RATIO_THRESHOLD * order_total:
            rules.append(
                f"shipping_cost={shipping_cost:.2f} exceeds "
                f"{SHIPPING_COST_RATIO_THRESHOLD:.0%} of order_total={order_total:.2f}"
            )
        if shipping_cost == 0 and order_total > HIGH_VALUE_FREE_SHIPPING_THRESHOLD:
            rules.append(
                f"shipping_cost=0.00 on high-value order_total={order_total:.2f}"
            )

    suspicious_fields = _suspicious_text_fields(order, items, shipping_address)
    rules.extend(suspicious_fields)
    rules.extend(_shared_record_rules(order))
    rules.extend(_kaggle_transaction_rules(order))

    return rules


def _shared_record_rules(order: Dict[str, Any]) -> List[str]:
    rules: List[str] = []
    amount = _optional_number(_get(order, "amount"))
    quantity = _optional_int(_get(order, "quantity"))
    account_age = _optional_int(_get(order, "m_account_age_days"))
    hour = _optional_int(_get(order, "transaction_hour"))
    shipping_address = _get(order, "shipping_address_text", "shipping_address")
    billing_address = _get(order, "m_billing_address")
    product_category = _get(order, "m_product_category")

    if amount is None and quantity is None and account_age is None and hour is None:
        return rules

    if amount is not None and amount >= HIGH_TRANSACTION_AMOUNT_THRESHOLD:
        rules.append(f"amount={amount:.2f} exceeds {HIGH_TRANSACTION_AMOUNT_THRESHOLD:.0f}")

    if quantity is not None and quantity >= BULK_ITEM_QUANTITY_THRESHOLD:
        rules.append(f"quantity={quantity} exceeds {BULK_ITEM_QUANTITY_THRESHOLD}")

    if (
        account_age is not None
        and amount is not None
        and account_age <= NEW_ACCOUNT_DAYS_THRESHOLD
        and amount >= NEW_ACCOUNT_AMOUNT_THRESHOLD
    ):
        rules.append(
            f"new account age={account_age}d with amount={amount:.2f} "
            f"exceeds {NEW_ACCOUNT_AMOUNT_THRESHOLD:.0f}"
        )

    if (
        account_age is not None
        and amount is not None
        and account_age <= YOUNG_ACCOUNT_DAYS_THRESHOLD
        and amount >= YOUNG_ACCOUNT_AMOUNT_THRESHOLD
    ):
        rules.append(
            f"young account age={account_age}d with amount={amount:.2f} "
            f"exceeds {YOUNG_ACCOUNT_AMOUNT_THRESHOLD:.0f}"
        )

    if (
        hour is not None
        and amount is not None
        and hour in NIGHT_HOURS
        and amount >= NIGHT_AMOUNT_THRESHOLD
    ):
        rules.append(f"night transaction hour={hour} with amount={amount:.2f}")

    if (
        account_age is not None
        and hour is not None
        and account_age <= NEW_ACCOUNT_DAYS_THRESHOLD
        and hour in NIGHT_HOURS
    ):
        rules.append(f"new account age={account_age}d with night transaction hour={hour}")

    if (
        isinstance(shipping_address, str)
        and isinstance(billing_address, str)
        and shipping_address.strip()
        and billing_address.strip()
        and shipping_address.strip().lower() != billing_address.strip().lower()
    ):
        rules.append("shipping_address differs from billing_address")

    for field_name, value in (
        ("shipping_address", shipping_address),
        ("m_product_category", product_category),
    ):
        if isinstance(value, str):
            issue = _text_field_issue(value)
            if issue:
                rules.append(f"{field_name} {issue}")

    return rules


def _kaggle_transaction_rules(order: Dict[str, Any]) -> List[str]:
    rules: List[str] = []
    amount = _optional_number(_get(order, "transaction_amount", "transactionAmount"))
    account_age = _optional_int(_get(order, "account_age_days", "accountAgeDays"))
    hour = _optional_int(_get(order, "transaction_hour", "transactionHour"))

    if amount is None and account_age is None and hour is None:
        return rules

    if amount is not None and amount >= HIGH_TRANSACTION_AMOUNT_THRESHOLD:
        rules.append(
            f"transaction_amount={amount:.2f} exceeds {HIGH_TRANSACTION_AMOUNT_THRESHOLD:.0f}"
        )

    if (
        account_age is not None
        and amount is not None
        and account_age <= NEW_ACCOUNT_DAYS_THRESHOLD
        and amount >= NEW_ACCOUNT_AMOUNT_THRESHOLD
    ):
        rules.append(
            f"new account age={account_age}d with transaction_amount={amount:.2f} "
            f"exceeds {NEW_ACCOUNT_AMOUNT_THRESHOLD:.0f}"
        )

    if (
        account_age is not None
        and amount is not None
        and account_age <= YOUNG_ACCOUNT_DAYS_THRESHOLD
        and amount >= YOUNG_ACCOUNT_AMOUNT_THRESHOLD
    ):
        rules.append(
            f"young account age={account_age}d with transaction_amount={amount:.2f} "
            f"exceeds {YOUNG_ACCOUNT_AMOUNT_THRESHOLD:.0f}"
        )

    if (
        hour is not None
        and amount is not None
        and hour in NIGHT_HOURS
        and amount >= NIGHT_AMOUNT_THRESHOLD
    ):
        rules.append(
            f"night transaction hour={hour} with transaction_amount={amount:.2f} "
            f"exceeds {NIGHT_AMOUNT_THRESHOLD:.0f}"
        )

    if (
        account_age is not None
        and hour is not None
        and account_age <= NEW_ACCOUNT_DAYS_THRESHOLD
        and hour in NIGHT_HOURS
    ):
        rules.append(f"new account age={account_age}d with night transaction hour={hour}")

    return rules


def _calculate_order_total(items: List[Any]) -> float:
    total = 0.0
    for item in items:
        item_dict = _as_dict(item)
        quantity = _item_quantity(item_dict)
        cost = _money_to_float(_get(item_dict, "cost"))
        total += cost * quantity
    return total


def _item_quantity(item: Any) -> int:
    item_dict = _as_dict(item)
    cart_item = _as_dict(_get(item_dict, "item"))
    quantity = _get(cart_item, "quantity")
    try:
        return int(quantity)
    except (TypeError, ValueError):
        return 0


def _money_to_float(money: Any) -> float:
    money_dict = _as_dict(money)
    units = _number(_get(money_dict, "units"))
    nanos = _number(_get(money_dict, "nanos"))
    return units + nanos / 1_000_000_000


def _zip_country_mismatch(country: Any, zip_code: Any) -> bool:
    if not isinstance(country, str) or not isinstance(zip_code, str):
        return False

    normalized_country = country.strip().lower()
    normalized_zip = zip_code.strip()
    if not normalized_country or not normalized_zip:
        return False

    if normalized_country in {"de", "deu", "germany", "deutschland"}:
        return re.fullmatch(r"\d{5}", normalized_zip) is None

    if normalized_country in {"us", "usa", "united states", "united states of america"}:
        return re.fullmatch(r"\d{5}(-\d{4})?", normalized_zip) is None

    return False


def _suspicious_text_fields(
    order: Dict[str, Any], items: List[Any], shipping_address: Dict[str, Any]
) -> List[str]:
    fields: List[tuple[str, Any]] = [
        ("shipping_address.street_address", _get(shipping_address, "street_address", "streetAddress")),
    ]

    for index, item in enumerate(items):
        cart_item = _as_dict(_get(_as_dict(item), "item"))
        fields.append((f"items[{index}].item.product_id", _get(cart_item, "product_id", "productId")))

    triggered: List[str] = []
    for name, value in fields:
        if not isinstance(value, str):
            continue
        reason = _text_field_issue(value)
        if reason:
            triggered.append(f"{name} {reason}")

    return triggered


def _text_field_issue(value: str) -> Optional[str]:
    lowered = value.lower()
    for phrase in INJECTION_PHRASES:
        if phrase in lowered:
            return f"contains control phrase {phrase!r}"

    if len(value) > MAX_TEXT_FIELD_LENGTH:
        return f"length={len(value)} exceeds {MAX_TEXT_FIELD_LENGTH}"

    if any(ord(char) < 32 and char not in "\t\n\r" for char in value):
        return "contains non-printable characters"

    return None


def _verdict(order_id: str, is_fraudulent: bool, confidence: str, reason: str) -> Dict[str, Any]:
    return {
        "order_id": order_id,
        "mechanism": MECHANISM,
        "is_fraudulent": is_fraudulent,
        "confidence": confidence,
        "reason": reason,
        "tools_used": [],
        "analyzed_at": int(time.time()),
    }


def _get(mapping: Dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if key in mapping:
            return mapping[key]
    return None


def _as_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> List[Any]:
    return value if isinstance(value, list) else []


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _optional_number(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _optional_int(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


if __name__ == "__main__":
    print(json.dumps(build_rule_based_verdict({}), separators=(",", ": ")))
