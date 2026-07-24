# fraud-detection-agent

The LLM ReAct agent for the fraud comparison: a tool-calling agent that reasons
over empirical fraud rates computed from a real training split, rather than a
trained model or fixed rules. Managed with [uv](https://docs.astral.sh/uv/).

Shared pieces live in the sibling package `fraud-shared` (`src/fraud-shared`):
the `Decision` + `Detector` contract, the dataset splits, the loader, the scorer,
and the cross-approach benchmark harness. Every approach (rule, ML, agent) depends
on it, so all read the same data and are scored the same way.

## Layout
```
fraud_detection_agent/
  agent.py                 SYSTEM_PROMPT + analyze_order() -- the ReAct loop
  tools.py                 four fraud-signal tools, backed by reference.db
  llm_backends.py          Gemini + DeepInfra backends behind one interface
  detector.py              AgentDetector: the Detector-contract wrapper
  run_evaluation.py        concurrent evaluation runner (see below)
  build_reference_db.py    builds reference.db from a training split
  adapt_shared_split.py    fraud-shared's schema -> ours (rename-only)
  inject_capture.py        Kafka-based live evaluation (dev/eval tooling)
  run_local.py             two mock orders through the full loop, no Kafka
  risk_bands.py            shared amount/tenure/hour band definitions
data/
  reference.db             built artifact, NOT checked in -- see Setup
```

## Setup
```bash
uv sync                   # from the repo root
```

Create `src/fraud-detection-agent/.env` with at least:
```
DEEPINFRA_API_KEY=...
```
`AgentDetector` defaults to DeepInfra (model `openai/gpt-oss-120b`) when
`FRAUD_LLM_PROVIDER` is unset -- Gemini's free-tier daily quota (20 requests/day) makes
it unusable for any real batch evaluation, so it is not the default here. Gemini
is still fully available: set `FRAUD_LLM_PROVIDER=gemini` and `GEMINI_API_KEY=...` to
use it instead (e.g. for local one-off testing). `DEEPINFRA_MODEL` overrides the
model if you want a different one than the validated default.

## Pipeline

All commands below assume you're in this directory (`cd src/fraud-detection-agent`
from the repo root) -- every relative path in this pipeline, including
`--db data/reference.db`, is resolved from here. `uv run` still works correctly
run this way; it discovers the workspace root on its own. Running these from the
repo root instead will "succeed" but silently write `reference.db` to the wrong
place (the repo root, not here), which `AgentDetector` will never find.

**1. Get fraud-shared's canonical split** (same split every approach trains/tests
on):
```bash
git show origin/fraud-shared:src/fraud-shared/dataset/splits/train.jsonl > his_train.jsonl
git show origin/fraud-shared:src/fraud-shared/dataset/splits/test.jsonl  > his_test.jsonl
```

**2. Adapt it to this package's schema** (rename-only: `amount` ->
`transaction_amount`, `m_account_age_days` -> `account_age_days`; see the
docstring in `adapt_shared_split.py` for exactly why this shim exists instead of
teaching the tools two schemas):
```bash
uv run python -m fraud_detection_agent.adapt_shared_split --in his_train.jsonl --out train_orders.jsonl
```

**3. Build `reference.db`** from the training split only -- this is what the
agent's four tools query live, and it must never contain test-split rows (the
script's leakage guard refuses to proceed if `--test` overlaps `--train` at all):
```bash
uv run python -m fraud_detection_agent.build_reference_db \
    --train train_orders.jsonl --test his_test.jsonl --db data/reference.db
```
Nothing works without this step -- every tool call fails immediately if
`data/reference.db` doesn't exist.

**4. Run the evaluation** -- see the next section. Do **not** use
`fraud_shared.benchmark.benchmark()` directly for this detector.

## Running an evaluation

`fraud_shared.benchmark.benchmark()` scores every detector with a plain
sequential loop -- one `detector.score(record)` call at a time. That's fine for
cheap mechanisms, but `AgentDetector.score()` drives a multi-round LLM
tool-calling loop (~15-25s/order); at fraud-shared's full test split that's on
the order of weeks sequentially. Use `run_evaluation.py` instead, which scores
through a bounded, monitored thread pool against fraud-shared's own test.jsonl
directly (native schema, no adaptation needed -- only the training split needs
`adapt_shared_split.py`):

```bash
# Default: a stratified sample of 5000 records (see below for why).
uv run python -m fraud_detection_agent.run_evaluation --test his_test.jsonl

# Different sample size:
uv run python -m fraud_detection_agent.run_evaluation --test his_test.jsonl --limit 200

# Full file, no sampling:
uv run python -m fraud_detection_agent.run_evaluation --test his_test.jsonl --limit 0

# Save the JSON report alongside the printed one:
uv run python -m fraud_detection_agent.run_evaluation --test his_test.jsonl --output report.json
```

**`--limit` defaults to 5000, not the full file.** At the measured throughput of
~57 orders/min (concurrency 10), 5000 orders takes **~1.5 hours** and costs
**~$2** in DeepInfra usage, against **~36 hours and the full API cost** for all
125,000 orders in fraud-shared's complete test split -- with no resume/checkpoint
support, a 36-hour run also has to survive uninterrupted on a machine that won't
sleep or lose network. The stratified sampling (below) makes 5000 a genuinely
representative subset, not an arbitrary shortcut: a `--limit 5000` draw at the
fixed seed produces 251 fraud + 4749 legit, a 5.02% sample fraud rate against the
file's true 5.0136% rate -- a difference of 0.0064 percentage points. Pass
`--limit 0` to score the full file with no sampling when you're ready to commit
the time and cost for a final run, or any other `--limit N` for a different
sample size.

**Concurrency defaults to 10 and this is not an arbitrary choice** -- it's the
only level tested with no measurable degradation in error rate or latency. 25
and 50 were both tried and rejected: 25 showed a statistically significant spike
in the model's empty-completion failure rate (54% vs. a ~25% baseline at
concurrency 10), and 50 showed per-order latency roughly doubling with no
throughput gain (a saturated-capacity signature, not a config problem). Raising
it needs a fresh test at that level with the same kill-switch monitoring, not
just passing a bigger number:
```bash
uv run python -m fraud_detection_agent.run_evaluation --test his_test.jsonl --concurrency 20
# or: AGENT_EVAL_CONCURRENCY=20 uv run python -m fraud_detection_agent.run_evaluation --test his_test.jsonl
```

The runner has a live kill-switch: it tracks a rolling window of outcomes and
stops dispatching new orders (letting in-flight ones finish) if the rate-limit
error rate spikes or a SQLite error occurs at all -- a real evaluation run
should fail loudly and stop, not silently degrade into a wall of errors. The
printed and saved report includes a `diagnostics_*` breakdown
(`diagnostics_success` / `diagnostics_inconclusive` / `diagnostics_rate_limited`
/ `diagnostics_sqlite_error` / `diagnostics_other_error` counts) alongside the
usual precision/recall/F1/confusion matrix, plus `stopped_early` /
`stop_reason` if the kill-switch tripped. These are flat scalar fields (not a
nested dict) specifically so the report can be passed straight into
`fraud_shared.benchmark.printComparison()` alongside the ML/rule detectors'
reports without crashing.

`--output` saves the report as `{"agent": {...}}`, matching
`fraud_shared.benchmark.benchmark()`'s `{detector_name: report}` shape --
load it the same way you'd load a `benchmark()` result to compare against
the other approaches, no unwrapping needed.

Verdicts the model couldn't resolve (empty or unparseable final response, even
after one retry) are never silently treated as "not fraudulent" -- `AgentDetector`
marks these inconclusive and maps them to `isFraud=True` (flagged for review),
since the shared `Decision` contract has no abstain state and an uncertain
outcome should route to review, not get waved through.

## Compare against the other approaches

```python
from fraud_shared.benchmark import benchmark
from fraud_detection_agent.detector import AgentDetector

# NOTE: benchmark() is sequential -- fine for a small --limit sample to sanity
# check against other approaches, but use run_evaluation.py for a real run.
benchmark({"agent": AgentDetector()}, "his_test.jsonl", limit=50)
```
