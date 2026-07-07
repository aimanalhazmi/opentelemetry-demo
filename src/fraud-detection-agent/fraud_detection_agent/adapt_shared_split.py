#!/usr/bin/env python3
"""
adapt_shared_split.py — convert a fraud-shared split file (train.jsonl /
val.jsonl / test.jsonl, from the `fraud-shared` branch) into the schema
build_reference_db.py and inject_capture.py already consume.

Why this exists: the team switched to fraud-shared's random-stratified
50/25/25 split as the canonical dataset (see team decision — our own
temporal 80/20 split is retired). His records use different field names
than ours:

    his field            ours                  notes
    -------------------  --------------------  ----------------------------
    order_id             order_id              same
    amount               transaction_amount    rename only
    m_account_age_days   account_age_days      rename only; verified fully
                                                populated, numeric, sane
                                                range (1-365) before this
                                                script was written
    transaction_hour     transaction_hour      same
    label ("fraud"/      is_fraudulent (1/0)   string category -> int
    "legit")

This is the ONLY place that translation happens. agent.py, tools.py,
build_reference_db.py, and inject_capture.py are completely unaware his
schema exists at all -- they only ever see files already in our shape.
That's deliberate: if the canonical split or its schema changes again,
this is the one file that needs to change, not four.

Source of truth: his ACTUAL COMMITTED train.jsonl/val.jsonl/test.jsonl
files, not a re-run of his dataset.py against the raw CSV. Even a
seeded/stratified split can silently diverge across sklearn/pandas
versions -- re-deriving it independently risks reintroducing the exact
leakage bug this switch was meant to fix. Get his literal files, e.g.:

    git show origin/fraud-shared:src/fraud-shared/dataset/splits/train.jsonl > his_train.jsonl
    git show origin/fraud-shared:src/fraud-shared/dataset/splits/test.jsonl  > his_test.jsonl

Usage:
    python adapt_shared_split.py --in his_train.jsonl --out train_normalized.jsonl
    python adapt_shared_split.py --in his_test.jsonl  --out test_normalized.jsonl
"""

import argparse
import json
import sys

_LABEL_VALUES = {"fraud": 1, "legit": 0}


def adapt_record(record: dict) -> dict:
    """
    Map one fraud-shared record to our schema. Raises ValueError on a
    record this mapping can't handle (missing key, unrecognised label) so
    the caller can skip-and-count rather than silently emit a wrong row.
    """
    if record.get("label") not in _LABEL_VALUES:
        raise ValueError(f"unrecognised label: {record.get('label')!r}")

    adapted = {
        "order_id":           record["order_id"],
        "transaction_amount": float(record["amount"]),
        "account_age_days":   int(float(record["m_account_age_days"])),
        "transaction_hour":   int(record["transaction_hour"]),
        "is_fraudulent":      _LABEL_VALUES[record["label"]],
    }
    # Carry through everything else verbatim (m_-prefixed enrichment fields,
    # country, shipping_address, event_time, ...) in case a future consumer
    # wants them -- build_reference_db.py and inject_capture.py only read
    # the five canonical keys above and ignore the rest.
    passthrough = {
        k: v for k, v in record.items()
        if k not in ("order_id", "amount", "m_account_age_days", "transaction_hour", "label")
    }
    adapted.update(passthrough)
    return adapted


def adapt_file(in_path: str, out_path: str) -> None:
    skipped = 0
    written = 0
    with open(in_path) as fin, open(out_path, "w") as fout:
        for line_num, line in enumerate(fin, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                adapted = adapt_record(record)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
                skipped += 1
                print(f"[adapt_shared_split] Skipping malformed line {line_num}: {e}", file=sys.stderr)
                continue
            fout.write(json.dumps(adapted) + "\n")
            written += 1

    if skipped:
        print(f"[adapt_shared_split] Skipped {skipped} malformed line(s) total.", file=sys.stderr)
    print(f"[adapt_shared_split] Wrote {written} row(s) from {in_path} to {out_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--in", dest="in_path", required=True, help="Path to a fraud-shared split file (train.jsonl, val.jsonl, or test.jsonl).")
    parser.add_argument("--out", dest="out_path", required=True, help="Output path in our schema (order_id, transaction_amount, account_age_days, transaction_hour, is_fraudulent).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    adapt_file(args.in_path, args.out_path)


if __name__ == "__main__":
    main()
