"""Shared scoring for every approach (rule, ML, LLM, agent).

score compares predictions against the ground-truth labels and returns
precision / recall / F1 and the confusion matrix. Predictions map order_id to a
fraud flag; any order left out is reported as missing, never guessed. Pass
extraMetrics to add your own metrics on top of the core set.
"""

# Core keys every report carries; anything else is treated as an extra metric.
coreKeys = {
    "precision", "recall", "f1", "tp", "fp", "fn", "tn",
    "support_fraud", "support_legit", "n_scored", "n_missing", "missing_order_ids",
}


def score(predictions: dict, labels: dict, extraMetrics: dict | None = None) -> dict:
    tp = fp = fn = tn = 0
    missing = []
    for orderId, actual in labels.items():
        if orderId not in predictions:
            missing.append(orderId)
            continue
        predicted = 1 if predictions[orderId] else 0
        if predicted and actual:
            tp += 1
        elif predicted and not actual:
            fp += 1
        elif actual:
            fn += 1
        else:
            tn += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    report = {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "support_fraud": tp + fn,
        "support_legit": tn + fp,
        "n_scored": tp + fp + fn + tn,
        "n_missing": len(missing),
        "missing_order_ids": missing,
    }
    for name, fn_ in (extraMetrics or {}).items():
        report[name] = fn_(predictions, labels)
    return report


def extraKeys(report: dict) -> list:
    return [k for k in report if k not in coreKeys]


def printReport(report: dict, name: str = "mechanism") -> None:
    print(f"== {name} ==")
    print(f"precision={report['precision']:.3f} recall={report['recall']:.3f} "
          f"f1={report['f1']:.3f}")
    print(f"confusion TP={report['tp']} FP={report['fp']} "
          f"FN={report['fn']} TN={report['tn']}")
    print(f"scored={report['n_scored']} "
          f"(fraud={report['support_fraud']}, legit={report['support_legit']})")
    for key in extraKeys(report):
        print(f"{key}={report[key]}")
    if report["n_missing"]:
        print(f"missing={report['n_missing']} (not scored)")
