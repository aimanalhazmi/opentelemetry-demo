"""MLDetector: the trained pipeline behind the shared Detector interface.

With no arguments it loads the champion model from the MLflow registry and uses
the extended feature mode. Pass modelPath to load a local joblib instead. The
loaded model is cached for a TTL, and predictions can be served from an optional
LRU cache. Both are configured in config.yaml under serving.
"""

import json
import time
from collections import OrderedDict

import joblib

from fraud_shared.contracts import Decision, Detector

from fraud_detection.config import Config
from fraud_detection.features import featurize, recordFromOrder
from fraud_detection.ml_detector import registry


class LRU:
    def __init__(self, cap: int):
        self.cap = cap
        self.data = OrderedDict()

    def get(self, key):
        if key in self.data:
            self.data.move_to_end(key)
            return self.data[key]
        return None

    def put(self, key, value) -> None:
        self.data[key] = value
        self.data.move_to_end(key)
        if len(self.data) > self.cap:
            self.data.popitem(last=False)


class MLDetector(Detector):
    name = "ml"

    def __init__(self, modelPath: str | None = None, mode: str | None = None,
                 threshold: float | None = None, config: Config | None = None):
        self.config = config or Config.load()
        self.modelPath = modelPath
        self.mode = mode or self.config.mode
        self.threshold = (threshold if threshold is not None
                          else self.config.training.get("threshold", 0.5))
        self.ttl = self.config.serving.get("model_cache_ttl_sec", 300)
        cacheSize = self.config.serving.get("prediction_cache_size", 0)
        self.cache = LRU(cacheSize) if cacheSize > 0 else None
        self.model = None
        self.loadedAt = 0.0

    def pipeline(self):
        if self.model is None or time.time() - self.loadedAt > self.ttl:
            self.model = self.loadModel()
            self.loadedAt = time.time()
        return self.model

    def loadModel(self):
        if self.modelPath:
            return joblib.load(self.modelPath)
        return registry.loadChampion(self.config.mlflow)

    def predict(self, features: dict) -> float:
        key = json.dumps(features, sort_keys=True) if self.cache is not None else None
        if key is not None:
            hit = self.cache.get(key)
            if hit is not None:
                return hit
        prob = float(self.pipeline().predict_proba([features])[0][1])
        if key is not None:
            self.cache.put(key, prob)
        return prob

    def score(self, record: dict) -> Decision:
        prob = self.predict(featurize(record, self.mode))
        return Decision(
            orderId=record.get("order_id", ""),
            isFraud=prob >= self.threshold,
            confidence=prob,
            reason=f"ml score={prob:.2f} (threshold={self.threshold})",
            detector="ml",
        )

    def detect(self, order: dict) -> Decision:
        return self.score(recordFromOrder(order))

    def metrics(self, decisions: dict, labels: dict) -> dict:
        from sklearn.metrics import average_precision_score, roc_auc_score

        ids = [i for i in decisions if i in labels]
        truth = [labels[i] for i in ids]
        scores = [decisions[i].confidence for i in ids]
        if len(set(truth)) < 2:
            return {}
        return {
            "pr_auc": average_precision_score(truth, scores),
            "roc_auc": roc_auc_score(truth, scores),
        }
