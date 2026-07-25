# CNAE — Agentic Fraud Detection on the OpenTelemetry Astronomy Shop

This project extends the OpenTelemetry Astronomy Shop with a **live, switchable
fraud-detection subsystem**. When an order is placed, it is scored in real time by
one of four interchangeable mechanisms — a rule baseline, an ML model, a plain LLM,
and a ReAct agent — selected at runtime via a feature flag, with full metrics in
Grafana.

> The upstream OpenTelemetry Demo README is preserved as **[MAINREADME.md](./MAINREADME.md)**.

## What we built

- **`checkout`** now emits the customer `user_id` on the Kafka `orders` message
  (used as the key for user-level features). The shop's business logic is otherwise
  unchanged and stays off the fraud critical path.
- **`fraud-router`** — a Kafka consumer that turns each order into a feature record
  (enrichment + a stand-in account service) and routes it to the active detector.
- **Four detectors behind one `POST /score` contract** (`Detector.score(record) -> Decision`):
  - `fraud-rule` — rule baseline
  - `fraud-ml` — trained champion model (served via MLflow-exported `serving_model.joblib`)
  - `fraud-llm` — single-shot LLM classification
  - `fraud-agent` — ReAct agent that calls its own tools
- **Runtime switching** of the active detector via a **flagd** feature flag
  (`fraudDetector`), no redeploy.
- **Observability**: the router emits OpenTelemetry metrics (verdicts, failures,
  latency) to the collector → Prometheus → a provisioned **Grafana dashboard**.

### Architecture

```
frontend/UI ─▶ checkout ──(OrderResult + user_id)──▶ Kafka "orders"
                                                        │
                                                        ▼
                                                  fraud-router ──(flagd: which detector?)
                                                        │
                        ┌───────────────┬───────────────┼───────────────┐
                        ▼               ▼               ▼               ▼
                    fraud-rule      fraud-ml       fraud-llm       fraud-agent   (POST /score)
                        └───────────────┴───────────────┴───────────────┘
                                                        │
                                       verdict → logs + OTel metrics → Prometheus → Grafana
```

## Prerequisites

- Docker + Docker Compose, and `make`.
- **ML**: `src/fraud-detection-ml/serving_model.joblib` (created automatically by
  training; or run `uv run python export_serving_model.py` in that folder).
- **LLM / agent**: copy `fraud-llm.env.example` to `fraud-llm.env` and fill in your
  provider + API key. The Makefile loads `fraud-llm.env` automatically.
- **Agent**: build `src/fraud-detection-agent/data/reference.db` from the training
  split. Run inside `src/fraud-detection-agent/`:

  ```bash
  uv run python -m fraud_detection_agent.build_reference_db \
    --train train_orders.jsonl --db data/reference.db
  ```

  (Optionally add `--test test_orders.jsonl` for the leakage-guard check if you
  generate a test split.)

`rule` and `ml` need no external keys.

## Run

```bash
make start-minimal      # lighter stack (recommended for local testing)
# or
make start              # full demo
```

Open the shop at `http://localhost:8080`. Orders are also generated automatically by
the load generator, so the pipeline has traffic without manual clicks.

Watch verdicts:

```bash
docker logs -f fraud-router
# router: order=<id> detector=<rule|ml|llm|agent> verdict={... 'isFraud': ...}
```

## Switch the active detector

Two ways, both change the same `fraudDetector` flag:

**Full demo (`make start`) — flagd UI:** open `http://localhost:8080/feature` and set
`fraudDetector` to `rule` / `ml` / `llm` / `agent`. (The flagd UI ships only with the
full demo, not the minimal stack.)

**Any stack — our script (does the same thing):**

```bash
bash switch-detector.sh rule      # or: ml | llm | agent
```

Either way it flips the `fraudDetector` flag in `src/flagd/demo.flagd.json`; flagd
hot-reloads and the next order is scored by the new backend. If the change doesn't
take effect within ~10s (macOS file-watch), restart flagd:

```bash
docker compose --env-file .env --env-file .env.override -f docker-compose.minimal.yml restart flagd
```

## Observe metrics

Open Grafana at `http://localhost:8080/grafana` → **Dashboards → Demo → Fraud Detection**.
Panels (split per detector): verdict rate, p95 scoring latency, failures, and totals.

To query manually (Grafana → Explore → Prometheus datasource):

```promql
sum by (detector, outcome) (rate(fraud_verdicts_total[5m]))
histogram_quantile(0.95, sum by (le, detector) (rate(fraud_scoring_duration_seconds_bucket[5m])))
sum by (detector) (rate(fraud_scoring_failures_total[5m]))
```

A detector's series only appears after it has scored at least one order.

## Inspect Kafka (optional)

```bash
# total messages on the orders topic (run twice; if it grows, orders are still coming)
docker exec kafka /opt/kafka/bin/kafka-get-offsets.sh \
  --bootstrap-server kafka:9092 --topic orders

# router consumer lag
docker exec kafka /opt/kafka/bin/kafka-consumer-groups.sh \
  --bootstrap-server kafka:9092 --describe --group fraud-detection-router
```

## Services

| Service        | Role                                                        |
|----------------|-------------------------------------------------------------|
| `fraud-router` | consumes `orders`, enriches, routes to the active detector  |
| `fraud-rule`   | rule-based `/score`                                          |
| `fraud-ml`     | ML champion model `/score`                                   |
| `fraud-llm`    | single-shot LLM `/score`                                     |
| `fraud-agent`  | ReAct agent `/score` (pulls its own tools)                  |

Detector images build from `Dockerfile.serve` in each service folder; `fraud-ml` uses its own `Dockerfile` with a uvicorn command.

## Layout

- `src/fraud-detection-router/` — router/consumer, enrichment, metrics
- `src/fraud-detection-{rule-based,ml,llm,agent}/` — the four detectors + `score_server.py`
- `src/fraud-shared/` — shared `Decision`/`Detector` contracts, benchmark, scorer, serving helper, LLM config
- `src/flagd/demo.flagd.json` — the `fraudDetector` flag
- `src/grafana/provisioning/dashboards/demo/fraud-detection.json` — the dashboard
- `kubernetes/fraud/fraud.yaml` — Kubernetes manifests (Deployment/Service/HPA)
- `switch-detector.sh` — flip the active detector
