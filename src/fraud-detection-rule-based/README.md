# Fraud Detection Rule-Based

Rule-based baseline for the shared fraud benchmark. It implements the shared
`Detector.score(record) -> Decision` interface, so the benchmark harness can call
it without knowing the internal rule logic.

## Benchmark

From the repository root:

```bash
PYTHONPATH=src/fraud-shared:src/fraud-detection-rule-based \
python3 -m fraud_shared.benchmark \
  --detector rule=fraud_detection_rule_based.detector:RuleBasedDetector \
  --test src/fraud-shared/dataset/splits/test.jsonl \
  --limit 1000
```

The callable entry point is:

```text
fraud_detection_rule_based.detector:RuleBasedDetector
```

For comparison with other approaches, pass this detector path together with the
ML/LLM/agent detector paths to `fraud_shared.benchmark`.

## Current quick result

Using the shared test split with `--limit 1000`:

```text
precision=0.393 recall=0.490 f1=0.436
```
