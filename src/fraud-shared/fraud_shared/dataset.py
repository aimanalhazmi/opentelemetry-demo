"""Build the benchmark splits: raw CSV -> flat records -> train/val/test.

Each output line is one flat record with every dataset column present. Columns
that exist in the live system keep a plain name; the rest carry an m_ prefix. The
label is kept separate. The three splits are the shared benchmark for every
approach; each approach applies its own feature transform on top.

  uv run python -m fraud_shared.dataset --from-csv dataset/raw/ecommerce_fraud.csv
"""

import argparse
import json
from pathlib import Path
from typing import Any

from sklearn.model_selection import train_test_split

seed = 42

projectRoot = Path(__file__).resolve().parents[1]
datasetDir = projectRoot / "dataset"
rawDir = datasetDir / "raw"
splitsDir = datasetDir / "splits"

trainRatio, valRatio, testRatio = 0.50, 0.25, 0.25

# Columns that map to a field the live system (OrderResult) delivers at runtime.
matchedColumns = {
    "order_id": "Transaction ID",
    "amount": "Transaction Amount",
    "quantity": "Quantity",
    "country": "Customer Location",
    "shipping_address": "Shipping Address",
    "event_time": "Transaction Date",
    "transaction_hour": "Transaction Hour",
}

# Columns not available from the live system, carried with an m_ prefix.
missingColumns = {
    "customer_id": "Customer ID",
    "customer_age": "Customer Age",
    "account_age_days": "Account Age Days",
    "device_used": "Device Used",
    "payment_method": "Payment Method",
    "ip_address": "IP Address",
    "billing_address": "Billing Address",
    "product_category": "Product Category",
}

labelColumn = "Is Fraudulent"

numericFields = {"amount", "quantity", "transaction_hour",
                 "m_customer_age", "m_account_age_days"}


def toNumber(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return int(number) if number.is_integer() else number


def cast(name: str, value) -> Any:
    if value is None:
        return None
    if name in numericFields:
        return toNumber(value)
    return str(value)


def rowToRecord(row: dict) -> dict:
    record = {}
    for name, col in matchedColumns.items():
        record[name] = cast(name, row.get(col))
    for name, col in missingColumns.items():
        key = "m_" + name
        record[key] = cast(key, row.get(col))
    label = int(float(row.get(labelColumn, 0) or 0))
    record["label"] = "fraud" if label == 1 else "legit"
    return record


def stratifiedSample(frame, n: int):
    """Sample n rows keeping the fraud ratio of the full data."""
    sample, _ = train_test_split(
        frame, train_size=n, stratify=frame[labelColumn], random_state=seed)
    return sample


def fromCsv(path: str, maxRows: int | None = None) -> list[dict]:
    import pandas as pd
    frame = pd.read_csv(path)
    if maxRows is not None and len(frame) > maxRows:
        frame = stratifiedSample(frame, maxRows)
    return [rowToRecord(row) for row in frame.to_dict("records")]


def splitAndWrite(records: list[dict]) -> None:
    labels = [r["label"] for r in records]
    holdout = valRatio + testRatio
    train, temp = train_test_split(
        records, test_size=holdout, stratify=labels, random_state=seed)
    val, test = train_test_split(
        temp, test_size=testRatio / holdout,
        stratify=[r["label"] for r in temp], random_state=seed)

    splitsDir.mkdir(parents=True, exist_ok=True)
    for name, part in [("train", train), ("val", val), ("test", test)]:
        with open(splitsDir / f"{name}.jsonl", "w") as handle:
            for record in part:
                handle.write(json.dumps(record) + "\n")
        fraud = sum(r["label"] == "fraud" for r in part)
        print(f"{name}: {len(part)} records, {fraud} fraud ({100 * fraud / len(part):.1f}%)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build train/val/test splits from the raw CSV.")
    parser.add_argument("--from-csv", default=str(rawDir / "ecommerce_fraud.csv"))
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    records = fromCsv(args.from_csv, args.max_rows)
    print(f"Loaded {len(records)} records from {args.from_csv}")
    splitAndWrite(records)


if __name__ == "__main__":
    main()
