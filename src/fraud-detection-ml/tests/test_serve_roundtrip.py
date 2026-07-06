"""Round-trip tests for the Kafka transport (no broker needed).

Splitting a record into (proto value + headers + timestamp) and rebuilding it
must yield the identical feature vector: what we send is what we get back.

  uv run pytest tests/test_serve_roundtrip.py -v
"""

from fraud_detection.features import featurize
from fraud_detection.serve import serialization as sz

record = {
    "order_id": "414d601b-996d-4b09-b524-273779df0867",
    "amount": 61.6,
    "quantity": 2,
    "country": "Jenningsmouth",
    "shipping_address": "83616 Scott Branch",
    "event_time": "2024-02-02 03:14:07",
    "transaction_hour": 3,
    "m_customer_id": "C1",
    "m_customer_age": 38,
    "m_account_age_days": 27,
    "m_device_used": "mobile",
    "m_payment_method": "credit card",
    "m_ip_address": "69.13.198.97",
    "m_billing_address": "83616 Scott Branch",
    "m_product_category": "home & garden",
    "label": "legit",
}


def kafkaParts(rec):
    value = sz.recordToOrder(rec).SerializeToString()
    headers = dict(sz.sideChannelHeaders(rec))
    timestampMs = sz.eventTimeToMillis(rec)
    return value, headers, timestampMs


def featuresFrom(value, headers, timestampMs, mode):
    return featurize(sz.rebuildRecord(value, headers, timestampMs), mode)


def testFeaturesIdenticalAfterRoundtrip():
    value, headers, ts = kafkaParts(record)
    for mode in ("matched", "extended"):
        assert featurize(record, mode) == featuresFrom(value, headers, ts, mode)


def testMatchedModeIgnoresSideChannel():
    value, headers, ts = kafkaParts(record)
    feats = featuresFrom(value, headers, ts, "matched")
    assert not any(k.startswith("m_") for k in feats)


def testSideChannelCarriesRealValues():
    value, headers, ts = kafkaParts(record)
    feats = featuresFrom(value, headers, ts, "extended")
    assert feats["m_product_category"] == "home & garden"
    assert feats["m_payment_method"] == "credit card"


def testEventTimeFromKafkaTimestamp():
    value, headers, ts = kafkaParts(record)
    assert featuresFrom(value, headers, ts, "matched")["txn_hour"] == 3.0


def testMissingSideChannelFallsBack():
    value, _, ts = kafkaParts(record)
    feats = featuresFrom(value, None, ts, "extended")
    assert feats["m_product_category"] == "NA"
    assert feats["m_has_ip"] == 0.0
