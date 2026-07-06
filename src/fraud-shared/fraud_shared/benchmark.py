"""Compare fraud approaches on the shared test split.

Each detector implements the Detector contract (score(record) -> Decision) and may
add its own metrics via Detector.metrics. The harness runs every detector over the
same records, scores them the same way, and prints one table. Pass extraMetrics to
add metrics for all approaches, or a printer to control the output yourself.

  from fraud_shared.benchmark import benchmark
  benchmark({"ml": mlDetector, "rule": ruleDetector}, "dataset/splits/test.jsonl")
"""

from pathlib import Path

from fraud_shared.loader import loadLabels, loadRecords
from fraud_shared.scorer import coreKeys, score


def benchmark(detectors: dict, testPath: str | Path, limit: int | None = None,
              extraMetrics: dict | None = None, printer=None) -> dict:
    labels = loadLabels(testPath)
    records = list(loadRecords(testPath))
    if limit is not None:
        records = records[:limit]

    reports = {}
    for name, detector in detectors.items():
        decisions = {r["order_id"]: detector.score(r) for r in records}
        predictions = {orderId: d.isFraud for orderId, d in decisions.items()}
        report = score(predictions, labels, extraMetrics)
        report.update(detector.metrics(decisions, labels))
        reports[name] = report

    (printer or printComparison)(reports)
    return reports


def printComparison(reports: dict) -> None:
    extras = sorted({k for r in reports.values() for k in r if k not in coreKeys})
    columns = ["precision", "recall", "f1", "tp", "fp", "fn", "tn"] + extras
    header = f"{'approach':16s}" + "".join(f"{c:>10s}" for c in columns)
    print(header)
    print("-" * len(header))
    for name, r in reports.items():
        row = f"{name:16s}"
        for c in columns:
            value = r.get(c)
            if value is None:
                row += f"{'-':>10s}"
            elif isinstance(value, float):
                row += f"{value:>10.3f}"
            else:
                row += f"{value:>10}"
        print(row)


# Default test split shipped with fraud-shared (src/fraud-shared/dataset/splits/test.jsonl).
defaultTestPath = Path(__file__).resolve().parent.parent / "dataset" / "splits" / "test.jsonl"


def loadDetector(spec: str):
    """Turn a "name=module:factory" CLI spec into (name, detector instance).

    factory is any importable class or zero-arg callable that returns a Detector,
    e.g. "ml=fraud_detection.ml_detector.detector:MLDetector".
    """
    from importlib import import_module

    name, _, target = spec.partition("=")
    if not target:
        raise ValueError(f"detector spec must be name=module:factory, got {spec!r}")
    module, _, attr = target.partition(":")
    factory = getattr(import_module(module), attr)
    return name, factory()


def main() -> None:
    """Benchmark one or more detectors on the shared test split, no code changes needed.

      uv run python -m fraud_shared.benchmark \
          --detector ml=fraud_detection.ml_detector.detector:MLDetector

    Repeat --detector to compare several. Each factory is an importable Detector
    class (or zero-arg callable). Kept lazy so fraud-shared has no hard dependency
    on any approach; run from an env where those packages are installed.
    """
    import argparse

    parser = argparse.ArgumentParser(description="Benchmark detectors on the shared test split.")
    parser.add_argument("--detector", action="append", default=[], metavar="name=module:factory",
                        help="repeatable; default: ml=fraud_detection.ml_detector.detector:MLDetector")
    parser.add_argument("--test", default=str(defaultTestPath))
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    specs = args.detector or ["ml=fraud_detection.ml_detector.detector:MLDetector"]
    detectors = dict(loadDetector(s) for s in specs)
    benchmark(detectors, args.test, limit=args.limit)


if __name__ == "__main__":
    main()
