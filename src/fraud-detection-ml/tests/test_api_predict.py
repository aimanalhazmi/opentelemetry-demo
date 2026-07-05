"""End-to-end test for the /predict endpoint (tiny model, no broker).

Trains a small model on featurized records, points the endpoint at it, and
checks that posting a flat record returns a well-formed decision.
"""

import joblib
import pytest
from sklearn.feature_extraction import DictVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from fraud_detection.features import featurize
from fraud_detection.serve import api


def makeRecord(amount, accountAge, label):
    return {
        "order_id": "T1",
        "amount": amount,
        "quantity": 2,
        "country": "Jenningsmouth",
        "shipping_address": "83616 Scott Branch",
        "event_time": "2024-02-02 03:14:07",
        "m_account_age_days": accountAge,
        "m_payment_method": "credit card",
        "m_product_category": "home & garden",
        "label": label,
    }


def trainTinyModel(path, mode):
    records = ([makeRecord(30, 400, "legit") for _ in range(4)] +
               [makeRecord(2000, 2, "fraud") for _ in range(4)])
    features = [featurize(r, mode) for r in records]
    labels = [1 if r["label"] == "fraud" else 0 for r in records]
    pipe = Pipeline([("vec", DictVectorizer(sparse=True)), ("clf", LogisticRegression())])
    pipe.fit(features, labels)
    joblib.dump(pipe, path)


@pytest.fixture
def client(tmp_path, monkeypatch):
    modelPath = tmp_path / "model.joblib"
    trainTinyModel(str(modelPath), "extended")
    monkeypatch.setenv("MODEL_PATH", str(modelPath))
    monkeypatch.setenv("FEATURE_MODE", "extended")
    api.detector = None
    return TestClient(api.app)


def testHealthReportsMode(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["mode"] == "extended"


def testPredictReturnsDecision(client):
    record = makeRecord(2000, 2, "fraud")
    body = client.post("/predict", json=record).json()
    assert body["orderId"] == record["order_id"]
    assert body["detector"] == "ml"
    assert 0.0 <= body["confidence"] <= 1.0
    assert isinstance(body["isFraud"], bool)
