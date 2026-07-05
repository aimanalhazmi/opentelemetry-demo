"""Tests for the shared loader, scorer, and benchmark harness."""

import json

from fraud_shared.benchmark import benchmark
from fraud_shared.contracts import Decision, Detector
from fraud_shared.loader import loadLabels, loadRecords
from fraud_shared.scorer import score

labels = {"a": 1, "b": 0, "c": 1, "d": 0}


def testPerfectPredictions():
    report = score({"a": True, "b": False, "c": True, "d": False}, labels)
    assert report["precision"] == 1.0
    assert report["recall"] == 1.0
    assert report["f1"] == 1.0
    assert (report["tp"], report["fp"], report["fn"], report["tn"]) == (2, 0, 0, 2)


def testConfusionAndMetrics():
    report = score({"a": True, "b": True, "c": False, "d": False}, labels)
    assert (report["tp"], report["fp"], report["fn"], report["tn"]) == (1, 1, 1, 1)
    assert report["precision"] == 0.5
    assert report["recall"] == 0.5


def testMissingVerdictsReported():
    report = score({"a": True, "b": False}, labels)
    assert report["n_scored"] == 2
    assert report["n_missing"] == 2
    assert set(report["missing_order_ids"]) == {"c", "d"}


def testLoaderStripsLabel(tmp_path):
    path = tmp_path / "test.jsonl"
    rows = [{"order_id": "a", "amount": 10, "label": "fraud"},
            {"order_id": "b", "amount": 20, "label": "legit"}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    records = list(loadRecords(path))
    assert all("label" not in r for r in records)
    assert loadLabels(path) == {"a": 1, "b": 0}


def testExtraMetricsMerged():
    countScored = lambda predictions, labels: len(predictions)
    report = score({"a": True, "b": False}, labels, {"n_predicted": countScored})
    assert report["n_predicted"] == 2


class AmountThreshold(Detector):
    name = "threshold"

    def score(self, record: dict) -> Decision:
        fraud = record.get("amount", 0) > 100
        return Decision(orderId=record["order_id"], isFraud=fraud,
                        confidence=1.0 if fraud else 0.0, reason="", detector=self.name)

    def metrics(self, decisions: dict, labels: dict) -> dict:
        return {"n_flagged": sum(d.isFraud for d in decisions.values())}


def testBenchmarkRunsDetectorsWithMetrics(tmp_path):
    path = tmp_path / "test.jsonl"
    rows = [{"order_id": "a", "amount": 500, "label": "fraud"},
            {"order_id": "b", "amount": 10, "label": "legit"}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    reports = benchmark({"threshold": AmountThreshold()}, path)
    assert reports["threshold"]["precision"] == 1.0
    assert reports["threshold"]["recall"] == 1.0
    assert reports["threshold"]["n_flagged"] == 1
