"""Read the shared test split for benchmarking.

loadRecords yields input-only records (label removed) so a mechanism never sees
the answer. loadLabels returns the ground truth for scoring.
"""

import json
from pathlib import Path
from typing import Iterator


def loadRecords(path: str | Path) -> Iterator[dict]:
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if line:
                record = json.loads(line)
                record.pop("label", None)
                yield record


def loadLabels(path: str | Path) -> dict[str, int]:
    labels = {}
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if line:
                record = json.loads(line)
                labels[record["order_id"]] = 1 if record["label"] == "fraud" else 0
    return labels
