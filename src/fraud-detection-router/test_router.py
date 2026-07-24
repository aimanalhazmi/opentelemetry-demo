from datetime import datetime, timezone

from main import OrderContext, active_detector, backend_url, enrich, header, money, profile, to_record, trace_id_from


def test_header_and_trace():
    headers = [("user_id", b"user-42"), ("traceparent", b"00-abc123-def-01")]
    assert header(headers, "user_id") == "user-42"
    assert header(headers, "missing") == ""
    assert trace_id_from(headers) == "abc123"
    assert trace_id_from([]) == ""


def test_money():
    assert money({"units": 5, "nanos": 500000000}) == 5.5
    assert money(None) == 0.0


def test_to_record():
    ctx = OrderContext(
        order={
            "items": [{"item": {"quantity": 2}, "cost": {"units": 10, "nanos": 0}}],
            "shipping_address": {"country": "US", "street_address": "1 A St"},
        },
        order_id="o1", user_id="u1", trace_id="t1",
        event_time=datetime(2026, 1, 1, 3, tzinfo=timezone.utc),
    )
    record = to_record(ctx)
    assert record["amount"] == 20.0
    assert record["quantity"] == 2
    assert record["country"] == "US"
    assert record["transaction_hour"] == 3


def test_backend_url():
    assert backend_url("rule") == "http://fraud-rule:8000/score"


def test_profile_is_deterministic():
    assert profile("u1") == profile("u1")
    assert 0 <= profile("u1")["account_age_days"] < 1000
    assert 18 <= profile("u1")["customer_age"] < 80


def test_enrich_adds_missing_fields():
    record = enrich({"shipping_address": "1 A St"}, "u1")
    assert record["m_account_age_days"] == profile("u1")["account_age_days"]
    assert record["m_payment_method"] == "credit_card"
    assert record["m_billing_address"] == "1 A St"


def test_active_detector_falls_back_when_flagd_down(monkeypatch):
    monkeypatch.setenv("FLAGD_OFREP_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("FRAUD_DETECTOR", "ml")
    assert active_detector() == "ml"
