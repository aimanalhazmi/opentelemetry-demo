# fraud-detection-cnae

The ML detector for the CNAE fraud comparison: training, validation, offline
evaluation, experiment tracking, and real-time inference (HTTP endpoint + Kafka).
Managed with [uv](https://docs.astral.sh/uv/).

Shared pieces live in the sibling package `fraud-shared` (`src/fraud-shared`):
the `Decision` + `Detector` contract, the dataset splits, the loader, the scorer,
and the cross-approach benchmark harness. Every approach (rule, ML, agent) depends
on it, so all read the same data and are scored the same way.

## Layout
```
config.yaml               models, hyperparameters, Optuna, MLflow, serving
fraud_detection/
  config.py               loads config.yaml
  features.py             featurize(record, mode) — the ML feature function
  ml_detector/
    models.py             estimator families built from the config
    tuning.py             Optuna search for XGBoost
    reporting.py          metrics, classification report, ROC/PR/confusion figures
    registry.py           MLflow tracking + Model Registry helpers
    train.py              train, track, select best, register champion
    detector.py           MLDetector: champion loading, model/prediction caching
    benchmark.py          offline test-split benchmark
  serve/                  Kafka transport, HTTP endpoint, the running service
  proto/                  vendored demo.proto + generated stub
```

## Setup
```bash
uv sync                   # from the repo root; add --extra nn for the PyTorch model
```

## Config
Everything training and serving needs is in `config.yaml`: the feature `mode`,
which `models` to train, per-model `hyperparameters`, the `optuna` switch, the
`mlflow` store and registered-model name, and the `serving` cache settings. Change
the file, not the code. All commands accept `--config path.yaml` to override it.

## Pipeline

**1. Build the splits** (in `fraud-shared`; stratified 50/25/25 — the shared benchmark):
```bash
cd ../fraud-shared
uv run python -m fraud_shared.dataset --from-csv dataset/raw/ecommerce_fraud.csv
```

**2. Train**, track, and register the champion:
```bash
uv run python -m fraud_detection.ml_detector.train
uv run python -m fraud_detection.ml_detector.train --limit 20000   # quick run
```
Trains every model in `config.yaml`, each in the pipeline
`DictVectorizer -> StandardScaler -> SMOTE -> estimator`, so resampling touches
only the training data and the same fitted transform serves a live order. It logs
params, metrics, and figures to MLflow, writes `reports/<mode>/` (metrics.json,
ROC/PR/confusion PNGs, classification report), then registers the best model by
`select_metric` and tags it `@champion` in the MLflow Model Registry.

Inspect the runs:
```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5001
```
Port 5000 is used by macOS AirPlay Receiver, so pass `--port 5001`.

**3. Benchmark the champion** on the held-out test split:
```bash
uv run python -m fraud_detection.ml_detector.benchmark
```

**Compare against the other approaches** with the shared harness. Each approach
implements the `Detector` contract (`score(record) -> Decision`):
```python
from fraud_shared.benchmark import benchmark
from fraud_detection.ml_detector.detector import MLDetector

benchmark({"ml": MLDetector()}, "../fraud-shared/dataset/splits/test.jsonl")
```

## Inference
`MLDetector()` with no arguments loads the registered champion and uses the
`extended` mode from the config. Pass a local model or mode explicitly when
needed:
```python
MLDetector()                                    # champion + config defaults
MLDetector(modelPath="model_extended.joblib")   # a specific local model
MLDetector(mode="matched")                       # champion, matched features
```
The loaded model is cached for `serving.model_cache_ttl_sec`, so a long-running
service picks up a newly promoted champion after the TTL without a restart. Set
`serving.prediction_cache_size` above 0 to add an LRU cache over repeated feature
vectors.

## Records and feature modes
A split row is a flat record with every dataset column. Columns the live system
delivers keep a plain name (`amount`, `quantity`, `country`, `shipping_address`,
`event_time`, ...); the rest carry an `m_` prefix (`m_payment_method`,
`m_billing_address`, `m_product_category`, ...). The label is separate.

`featurize(record, mode)` turns a record into features:

- **matched** — features from the live fields only (amount and quantity stats,
  country, address and text-risk flags, time features including day/month).
- **extended** — matched plus the `m_` features (customer age with an outlier
  flag, account age, device, payment method, IP, billing, product category).

The gap between the two modes shows what the `m_` columns would add if the system
collected them. Column mappings live in `fraud_shared/dataset.py`.

## Online serving (Kafka)
The detector can also run against the demo's Kafka instead of scoring a file.
Matched fields travel as the `OrderResult` proto value; the `dataset_only` block
and label travel in message headers (the side-channel).

Verify the transport with no broker:
```bash
uv run pytest tests/test_serve_roundtrip.py -v
```

Run against the existing Kafka (`KAFKA_ADDR` set):
```bash
python -m fraud_detection.serve.app                         # the consuming service
python -m fraud_detection.serve.producer --file dataset/splits/test.jsonl --limit 20
```
With no `MODEL_PATH` the service serves the champion; `MODEL_PATH` and
`FEATURE_MODE` override it. The HTTP endpoint is `fraud_detection.serve.api:app`.
