#!/usr/bin/env python3
"""
csv_to_orders.py — convert the Kaggle "Fraudulent E-Commerce Transactions"
CSV into agent-consumable labeled JSON orders, temporally split into a
training portion and a held-out test portion.

    train_orders.jsonl  -> feeds build_reference_db.py
    test_orders.jsonl   -> feeds inject_capture.py

LEAKAGE GUARD: the held-out test split must never be loaded into
reference.db. This script only performs the split; keeping the two output
files physically separate is what makes that guard enforceable downstream.

Usage:
    python csv_to_orders.py --csv Fraudulent_E-Commerce_Transaction_Data.csv
    python csv_to_orders.py --csv data.csv --split-ratio 0.8 --test-sample 2000 --seed 42
"""

import argparse
import csv
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime

# Columns this script maps to named fraud-signal fields (matched
# case-insensitively against the CSV header). Every other CSV column is
# passed through verbatim (snake_cased) so the same JSON order object works
# for the rule-engine and XGBoost arms too — see §4/§14 of the redesign spec.
REQUIRED_COLUMNS = {
    "order_id":           "Transaction ID",
    "transaction_amount": "Transaction Amount",
    "account_age_days":   "Account Age Days",
    "transaction_hour":   "Transaction Hour",
    "is_fraudulent":      "Is Fraudulent",
    "transaction_date":   "Transaction Date",
}

# Passthrough columns renamed on the way through so they can't be mistaken
# for the structured {street_address, city, ...} shipping_address dict used
# elsewhere in this codebase (proto Address / the old orders.sample.json
# schema) — in the Kaggle data these are single free-text strings.
_PASSTHROUGH_RENAMES = {
    "shipping_address": "shipping_address_text",
    "billing_address":  "billing_address_text",
}


def _to_snake_case(header: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", header.strip())
    return re.sub(r"_+", "_", s).strip("_").lower()


def _parse_is_fraudulent(raw: str) -> int:
    value = (raw or "").strip().lower()
    if value in ("1", "true", "yes", "fraud", "fraudulent"):
        return 1
    if value in ("0", "false", "no", "not_fraud", "legit", ""):
        return 0
    try:
        return 1 if float(value) != 0 else 0
    except ValueError:
        raise ValueError(f"Unrecognised Is Fraudulent value: {raw!r}")


def _parse_transaction_date(raw: str) -> datetime:
    value = (raw or "").strip()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue
    raise ValueError(f"Unrecognised Transaction Date format: {raw!r}")


def load_and_map_rows(csv_path: str) -> list:
    """
    Read the Kaggle CSV and map each row into an order dict: the mapped
    fraud-signal fields plus every other CSV column passed through verbatim.
    Rows with unparsable required fields are skipped and counted, not fatal
    — a single malformed row in a 1.47M-row file shouldn't abort the run.
    """
    with open(csv_path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        header_lookup = {h.strip().lower(): h for h in fieldnames}

        missing = [
            label for label in REQUIRED_COLUMNS.values()
            if label.lower() not in header_lookup
        ]
        if missing:
            raise ValueError(
                f"{csv_path} is missing required column(s): {missing}. "
                f"Found columns: {fieldnames}"
            )

        mapped_to_original = {
            key: header_lookup[label.lower()] for key, label in REQUIRED_COLUMNS.items()
        }
        original_mapped_columns = set(mapped_to_original.values())
        passthrough_headers = [h for h in fieldnames if h not in original_mapped_columns]

        rows = []
        skipped = 0
        for raw_row in reader:
            try:
                order_id = (raw_row[mapped_to_original["order_id"]] or "").strip()
                if not order_id:
                    raise ValueError("empty Transaction ID")
                tx_date = _parse_transaction_date(raw_row[mapped_to_original["transaction_date"]])
                order = {
                    "order_id":           order_id,
                    "transaction_amount": float(raw_row[mapped_to_original["transaction_amount"]]),
                    "account_age_days":   int(float(raw_row[mapped_to_original["account_age_days"]])),
                    "transaction_hour":   int(float(raw_row[mapped_to_original["transaction_hour"]])),
                    "is_fraudulent":      _parse_is_fraudulent(raw_row[mapped_to_original["is_fraudulent"]]),
                }
            except (ValueError, KeyError):
                skipped += 1
                continue

            for h in passthrough_headers:
                key = _to_snake_case(h)
                key = _PASSTHROUGH_RENAMES.get(key, key)
                order.setdefault(key, raw_row.get(h))

            order["_transaction_date"] = tx_date  # sort key only; stripped before writing
            rows.append(order)

        if skipped:
            print(f"[csv_to_orders] Skipped {skipped} row(s) with unparsable required fields.", file=sys.stderr)

        return rows


def temporal_split(rows: list, split_ratio: float) -> tuple:
    """Sort by Transaction Date ascending; earlier portion is train, later is held-out test."""
    rows_sorted = sorted(rows, key=lambda r: r["_transaction_date"])
    split_idx = int(len(rows_sorted) * split_ratio)
    return rows_sorted[:split_idx], rows_sorted[split_idx:]


def stratified_sample(rows: list, n: int, seed: int) -> list:
    """
    Sample up to n rows from `rows`, keeping the fraud/non-fraud split as
    close to even as the available pool allows. A pure random sample at the
    dataset's ~5% base rate would starve a small live-eval run of positive
    examples, so this deliberately over-represents fraud relative to the
    natural distribution — it trades realism for a test set that's actually
    informative at small N.
    """
    rng = random.Random(seed)
    fraud = [r for r in rows if r["is_fraudulent"] == 1]
    legit = [r for r in rows if r["is_fraudulent"] == 0]
    rng.shuffle(fraud)
    rng.shuffle(legit)

    n_fraud = min(n // 2, len(fraud))
    n_legit = min(n - n_fraud, len(legit))
    if n_fraud + n_legit < n:
        n_fraud = min(len(fraud), n - n_legit)  # backfill if one pool ran short

    sample = fraud[:n_fraud] + legit[:n_legit]
    rng.shuffle(sample)
    return sample


def representative_sample(rows: list, n: int, seed: int) -> list:
    """
    Sample up to n rows from `rows` via simple random sampling — preserves
    whatever fraud prevalence already exists in `rows` (e.g. the dataset's
    natural ~5% base rate), unlike stratified_sample's ~50/50 balancing.
    Use this when precision/recall/F1 need to reflect real-world class
    imbalance rather than being inflated by an artificially enriched
    positive rate.
    """
    rng = random.Random(seed)
    pool = list(rows)
    rng.shuffle(pool)
    return pool[:n]


def write_jsonl(rows: list, path: str) -> None:
    with open(path, "w") as f:
        for row in rows:
            clean = {k: v for k, v in row.items() if k != "_transaction_date"}
            f.write(json.dumps(clean) + "\n")


def summarize(name: str, rows: list) -> None:
    n = len(rows)
    fraud_n = sum(r["is_fraudulent"] for r in rows)
    rate = fraud_n / n if n else 0.0
    print(f"[csv_to_orders] {name}: {n} orders, {fraud_n} fraudulent ({rate:.1%})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--csv", required=True, help="Path to the Kaggle fraud transactions CSV.")
    parser.add_argument("--train-out", default="train_orders.jsonl", help="Output path for the training split (default: train_orders.jsonl).")
    parser.add_argument("--test-out", default="test_orders.jsonl", help="Output path for the held-out test split (default: test_orders.jsonl).")
    parser.add_argument("--split-ratio", type=float, default=0.8, help="Fraction of temporally-sorted rows used for training (default: 0.8).")
    parser.add_argument("--test-sample", type=int, default=None, help="If set, emit a sample of this size from the held-out test portion instead of the full split (for live eval runs).")
    parser.add_argument(
        "--test-sample-mode",
        choices=["balanced", "representative"],
        default="representative",
        help=(
            "How to build --test-sample (default: representative). "
            "'representative' does simple random sampling, preserving the "
            "held-out portion's actual fraud prevalence (e.g. roughly 5%%) -- "
            "use this for all reported metrics, since precision/recall/F1 are "
            "only meaningful against the dataset's real base rate. 'balanced' "
            "is an explicit opt-in that targets roughly even fraud/legit counts "
            "instead -- this INFLATES precision/F1 and should not be used for "
            "reported numbers, only for exploratory runs that want more "
            "positive examples to look at."
        ),
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for --test-sample (default: 42).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = load_and_map_rows(args.csv)
    print(f"[csv_to_orders] Loaded {len(rows)} usable orders from {args.csv}")

    train_rows, test_rows = temporal_split(rows, args.split_ratio)

    if args.test_sample is not None:
        full_test_n = len(test_rows)
        if args.test_sample_mode == "representative":
            test_rows = representative_sample(test_rows, args.test_sample, args.seed)
        else:
            test_rows = stratified_sample(test_rows, args.test_sample, args.seed)
        print(f"[csv_to_orders] Sampled {len(test_rows)} orders ({args.test_sample_mode}) "
              f"from the {full_test_n}-row held-out test portion.")

    id_counts = Counter(r["order_id"] for r in train_rows + test_rows)
    dupes = [oid for oid, c in id_counts.items() if c > 1]
    if dupes:
        print(
            f"[csv_to_orders] WARNING: {len(dupes)} duplicate order_id value(s) "
            f"across the split output (e.g. {dupes[:5]}) — inject_capture.py "
            f"will fail fast on a test file containing these.",
            file=sys.stderr,
        )

    write_jsonl(train_rows, args.train_out)
    write_jsonl(test_rows, args.test_out)

    summarize("train", train_rows)
    summarize("test", test_rows)
    print(f"[csv_to_orders] Wrote {args.train_out} and {args.test_out}")


if __name__ == "__main__":
    main()
