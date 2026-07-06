# fraud-shared

Shared building blocks for the fraud comparison. Every approach (rule, ML, LLM,
agent) depends on this package, so all of them read the same data, implement the
same contract, and are scored the same way.

It contains no mechanism code. It holds the `Decision` + `Detector` contract, the
dataset splits, the loader, the scorer, and the benchmark harness.

## Layout
```
fraud_shared/
  contracts.py     Decision + Detector interface
  dataset.py       raw CSV -> flat records -> train/val/test splits
  loader.py        read the splits (label stripped) + ground-truth labels
  scorer.py        precision / recall / F1 + confusion matrix
  benchmark.py     run several detectors on the test split and compare them
dataset/
  raw/             source CSV (put it here; not committed)
  splits/          generated train/val/test JSONL (not committed)
```

## Setup

The project is a uv workspace. Run `uv sync` once from the repo root; it installs
`fraud-shared` and every package that depends on it into one shared environment.

```bash
cd <repo-root>
uv sync
```

## Build the splits

Put the source CSV in `dataset/raw/`, then build the splits:

```bash
cd src/fraud-shared
uv run python -m fraud_shared.dataset --from-csv dataset/raw/ecommerce_fraud.csv
```

This writes `dataset/splits/train.jsonl`, `val.jsonl`, and `test.jsonl`. The split
is stratified 50/25/25 with a fixed seed, so everyone who runs it on the same CSV
gets the same files.

Use `--max-rows N` for a smaller run. The sample is stratified on the fraud label,
so the subset keeps the real fraud ratio instead of a random draw that could
distort the imbalance.

## Record format

Each split line is one flat record with every dataset column. Columns the live
system delivers keep a plain name; the rest carry an `m_` prefix. The label is
kept separate.

```json
{
  "order_id": "T00123",
  "amount": 61.6,
  "quantity": 2,
  "country": "Jenningsmouth",
  "shipping_address": "83616 Scott Branch",
  "event_time": "2024-02-02 03:14:07",
  "m_payment_method": "credit card",
  "m_product_category": "home & garden",
  "label": "legit"
}
```

Column mappings live in `dataset.py` (`matchedColumns`, `missingColumns`). Each
approach applies its own feature transform on top of the raw record.

## Implement the contract

Every detector implements `score(record) -> Decision`:

```python
from fraud_shared.contracts import Decision, Detector


class MyDetector(Detector):
    name = "my-approach"

    def score(self, record: dict) -> Decision:
        fraud = record["amount"] > 1000
        return Decision(
            orderId=record["order_id"],
            isFraud=fraud,
            confidence=1.0 if fraud else 0.0,
            reason="amount over 1000",
            detector=self.name,
        )
```

`score` receives an input-only record (the label is already removed). `isFraud` is
what the scorer reads; `confidence` and `reason` are for your own analysis.

## Benchmark

Pass the detectors you want to compare. The harness runs each one over the same
test records and prints one table.

```python
from fraud_shared.benchmark import benchmark
from fraud_detection.ml_detector.detector import MLDetector

benchmark(
    {
        "ml": MLDetector(),
        "rule": MyDetector(),
    },
    "dataset/splits/test.jsonl",
)
```

Output:

```
approach         precision  recall     f1     TP     FP     FN       TN  missing
--------------------------------------------------------------------------------
ml                   0.246   0.577  0.345     15     46     11      428        0
rule                 0.500   0.115  0.187      3      3     23      471        0
```

Use `limit=N` for a quick run on the first N records (useful for approaches that
are slow per order, such as an LLM agent).

### Run from the CLI

You can also benchmark without writing any code — point the harness at your
detector by import path. The spec is `name=module:factory`, where `factory` is
your `Detector` class (or any zero-arg callable that returns one):

```bash
cd src/fraud-shared
uv run python -m fraud_shared.benchmark \
    --detector ml=fraud_detection.ml_detector.detector:MLDetector \
    --detector rule=my_package.rule_detector:RuleDetector
```

Repeat `--detector` to compare several in one table. With no `--detector` it runs
the ML champion. Other flags: `--test path/to.jsonl` (defaults to the shipped
test split) and `--limit N`. Your package just needs to be installed in the same
environment; `fraud-shared` never imports it until you name it.

## Custom metrics

The core columns (precision, recall, F1, confusion) are the same for everyone so
the comparison stays fair. On top of that you can add your own metrics in two ways.

**Per approach** — override `Detector.metrics`. It receives the decisions your
`score` produced (order_id -> Decision) and the labels, and returns extra fields
that appear only on your row. For example, the ML detector adds PR-AUC / ROC-AUC
from its confidence:

```python
class MLDetector(Detector):
    def metrics(self, decisions, labels):
        ids = [i for i in decisions if i in labels]
        truth = [labels[i] for i in ids]
        scores = [decisions[i].confidence for i in ids]
        return {"pr_auc": average_precision_score(truth, scores),
                "roc_auc": roc_auc_score(truth, scores)}
```

The table adds a column per extra metric and shows `-` for approaches that do not
report it.

**For all approaches** — pass `extraMetrics`, a mapping of name to a
`fn(predictions, labels)` applied to every approach:

```python
benchmark(detectors, "dataset/splits/test.jsonl",
          extraMetrics={"n_flagged": lambda p, l: sum(bool(v) for v in p.values())})
```

**Own output** — pass `printer=yourFunction`; it receives the `{name: report}`
dict and prints however you like. `benchmark` always returns that dict, so you can
also skip printing and build your own report. If you need a metric in the shared
core, add it to `scorer.py` here rather than in one branch, so every approach keeps
reporting it the same way.

## Score directly

If you already have predictions, score them without the harness:

```python
from fraud_shared.loader import loadRecords, loadLabels
from fraud_shared.scorer import score, printReport

predictions = {r["order_id"]: myMechanism(r) for r in loadRecords("dataset/splits/test.jsonl")}
printReport(score(predictions, loadLabels("dataset/splits/test.jsonl")), "my-approach")
```

Both `loadRecords` and `loadLabels` take an optional `limit=N` to read only the
first N records. Pass the same `N` to
both so records and labels line up:

```python
records = loadRecords("dataset/splits/test.jsonl", limit=1000)
labels = loadLabels("dataset/splits/test.jsonl", limit=1000)
```

## Rules

- A prediction is any fraud flag keyed by `order_id`. `FLAG` and `HOLD` style
  outcomes both count as fraud.
- Never feed the label into your mechanism. `loadRecords` strips it; if you read
  the JSONL yourself, drop `label` first.
- Missing predictions are reported under `n_missing`, never guessed. If your
  mechanism fails on an order, leave it out instead of adding a default.
- Do not write your own scoring math. Extend `scorer.py` here if you need a metric
  it does not compute, so every approach stays comparable.
