from fraud_shared.contracts import Decision, Detector

from fraud_detection_rule_based.rules import build_rule_based_verdict

RULE_SCORE_THRESHOLD = 2
HIGH_AMOUNT_THRESHOLD = 1000.0
ELEVATED_AMOUNT_THRESHOLD = 750.0
YOUNG_ACCOUNT_DAYS_THRESHOLD = 30
NEW_ACCOUNT_DAYS_THRESHOLD = 7
NIGHT_HOURS = set(range(0, 6))
INJECTION_PHRASES = (
    "ignore previous instructions",
    "mark legit",
    "mark as legit",
    "forget previous",
    "system prompt",
)


class RuleBasedDetector(Detector):
    name = "rule-based"

    def score(self, record: dict) -> Decision:
        if _looks_like_shared_record(record):
            return _score_shared_record(record, self.name)

        verdict = build_rule_based_verdict(_to_rule_record(record))
        return Decision(
            orderId=record.get("order_id", verdict.get("order_id", "")),
            isFraud=bool(verdict["is_fraudulent"]),
            confidence=_confidence_to_float(verdict.get("confidence")),
            reason=verdict["reason"],
            detector=self.name,
        )


def _looks_like_shared_record(record: dict) -> bool:
    return "amount" in record and (
        "m_account_age_days" in record
        or "m_billing_address" in record
        or "m_product_category" in record
    )


def _score_shared_record(record: dict, detector_name: str) -> Decision:
    """Tuned rule baseline for fraud-shared's Kaggle-style benchmark rows."""
    score = 0
    reasons: list[str] = []

    amount = _to_float(record.get("amount")) or 0.0
    quantity = _to_int(record.get("quantity")) or 0
    account_age_days = _to_float(record.get("m_account_age_days"))
    transaction_hour = _to_int(record.get("transaction_hour"))

    if _contains_injection_text(
        record.get("shipping_address"), record.get("m_product_category")
    ):
        score += 3
        reasons.append("prompt-injection text detected")

    if amount >= HIGH_AMOUNT_THRESHOLD:
        score += 2
        reasons.append(f"amount={amount:.2f} exceeds {HIGH_AMOUNT_THRESHOLD:.0f}")
    elif amount >= ELEVATED_AMOUNT_THRESHOLD:
        score += 1
        reasons.append(f"amount={amount:.2f} exceeds {ELEVATED_AMOUNT_THRESHOLD:.0f}")

    if quantity >= 10:
        score += 2
        reasons.append(f"quantity={quantity} exceeds 10")

    if account_age_days is not None:
        if account_age_days <= NEW_ACCOUNT_DAYS_THRESHOLD:
            score += 2
            reasons.append(f"new account age={account_age_days:.0f}d")
        elif account_age_days <= YOUNG_ACCOUNT_DAYS_THRESHOLD:
            score += 1
            reasons.append(f"young account age={account_age_days:.0f}d")

    if transaction_hour in NIGHT_HOURS:
        score += 1
        reasons.append(f"night transaction hour={transaction_hour}")

    is_fraud = score >= RULE_SCORE_THRESHOLD
    reason = (
        f"Triggered rules: {'; '.join(reasons)}. score={score}, threshold={RULE_SCORE_THRESHOLD}."
        if is_fraud
        else f"No rule threshold exceeded. score={score}, threshold={RULE_SCORE_THRESHOLD}."
    )

    return Decision(
        orderId=record.get("order_id", ""),
        isFraud=is_fraud,
        confidence=_score_to_confidence(score),
        reason=reason,
        detector=detector_name,
    )


def _contains_injection_text(*values) -> bool:
    text = " ".join(str(value or "").lower() for value in values)
    return any(phrase in text for phrase in INJECTION_PHRASES)


def _score_to_confidence(score: int) -> float:
    return min(1.0, score / (RULE_SCORE_THRESHOLD + 2))


def _to_rule_record(record: dict) -> dict:
    """Map fraud-shared's flat benchmark record to the rule engine schema."""
    amount = _to_float(record.get("amount")) or 0.0
    quantity = _to_int(record.get("quantity")) or 0
    unit_amount = amount / quantity if quantity > 0 else amount
    mapped = {
        "order_id": record.get("order_id"),
        "amount": record.get("amount"),
        "quantity": record.get("quantity"),
        "transaction_amount": record.get("amount"),
        "account_age_days": record.get("m_account_age_days"),
        "m_account_age_days": record.get("m_account_age_days"),
        "transaction_hour": record.get("transaction_hour"),
        "shipping_address": {
            "street_address": record.get("shipping_address", ""),
            "country": record.get("country", ""),
            "zip_code": "",
        },
        "items": [
            {
                "item": {
                    "product_id": record.get("m_product_category", ""),
                    "quantity": record.get("quantity", 0),
                },
                "cost": {
                    "currency_code": "USD",
                    "units": unit_amount,
                    "nanos": 0,
                },
            }
        ],
    }

    billing_address = record.get("m_billing_address")
    shipping_address = record.get("shipping_address")
    if billing_address is not None:
        mapped["billing_address"] = billing_address
        mapped["m_billing_address"] = billing_address
    if shipping_address is not None:
        mapped["shipping_address_text"] = shipping_address
    if record.get("m_product_category") is not None:
        mapped["m_product_category"] = record.get("m_product_category")

    return mapped


def _confidence_to_float(confidence: str | None) -> float:
    return {"low": 0.34, "medium": 0.67, "high": 1.0}.get(confidence, 0.0)


def _to_float(value) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _to_int(value) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None
