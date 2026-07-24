"""HTTP endpoint for model inference.

Loads the MLDetector once and scores one featurized record per request. The
payload is a flat feature record (a test-split row without the label). With no
MODEL_PATH it serves the registered champion; the rest comes from config.yaml.
Optional env overrides: MODEL_PATH, FEATURE_MODE, THRESHOLD.

  uv run uvicorn fraud_detection.serve.api:app --port 8080
"""

import os

from fastapi import FastAPI

from fraud_detection.ml_detector.detector import MLDetector

app = FastAPI(title="fraud-detection-ml")
detector: MLDetector | None = None


def getDetector() -> MLDetector:
    global detector
    if detector is None:
        threshold = os.environ.get("THRESHOLD")
        detector = MLDetector(
            modelPath=os.environ.get("MODEL_PATH"),
            mode=os.environ.get("FEATURE_MODE"),
            threshold=float(threshold) if threshold else None,
        )
    return detector


@app.get("/health")
def health() -> dict:
    active = getDetector()
    return {"status": "ok", "mode": active.mode, "threshold": active.threshold}


@app.post("/predict")
def predict(record: dict) -> dict:
    return getDetector().score(record).toDict()


@app.post("/score")
def score(record: dict) -> dict:
    return getDetector().score(record).toDict()
