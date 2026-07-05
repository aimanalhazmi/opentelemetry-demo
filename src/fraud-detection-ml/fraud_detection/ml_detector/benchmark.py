"""Benchmark the champion model on the held-out test split.

Runs the model over the test records, scores it with the shared scorer, and adds
the probability-based PR-AUC / ROC-AUC that only the ML approach can report. With
no --model it uses the registered champion and the config feature mode.

  uv run python -m fraud_detection.ml_detector.benchmark
"""

import argparse

from sklearn.metrics import average_precision_score, roc_auc_score

from fraud_shared.loader import loadLabels, loadRecords
from fraud_shared.scorer import printReport, score

from fraud_detection.config import Config
from fraud_detection.features import featurize
from fraud_detection.ml_detector.detector import MLDetector


def run(testPath: str, detector: MLDetector) -> dict:
    labels = loadLabels(testPath)
    records = list(loadRecords(testPath))

    probs = detector.pipeline().predict_proba(
        [featurize(r, detector.mode) for r in records])[:, 1]
    predictions = {r["order_id"]: bool(p >= detector.threshold)
                   for r, p in zip(records, probs)}

    report = score(predictions, labels)
    printReport(report, f"ml ({detector.mode})")

    truth = [labels[r["order_id"]] for r in records]
    print(f"PR-AUC={average_precision_score(truth, probs):.3f} "
          f"ROC-AUC={roc_auc_score(truth, probs):.3f}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark the champion model on the test split.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--test", default=None)
    parser.add_argument("--model", default=None, help="local joblib path (default: champion)")
    args = parser.parse_args()

    cfg = Config.load(args.config)
    detector = MLDetector(modelPath=args.model, config=cfg)
    run(args.test or cfg.split("test"), detector)


if __name__ == "__main__":
    main()
