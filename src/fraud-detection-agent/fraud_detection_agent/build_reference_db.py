#!/usr/bin/env python3
"""
build_reference_db.py — build the read-only reference.db from train_orders.jsonl.

Run once, offline, before evaluation. Reads ONLY the training split.

LEAKAGE GUARD: never point --train at the held-out test split. reference.db
is queried live by the agent's tools; if test rows end up in it, the agent
is being scored on data it can see through the back door. See the redesign
spec, §3.

Pass --test alongside --train to get a CONTENT-based check of this: before
writing anything to reference.db, this script reads the order_id set from
both files and refuses to proceed if they overlap at all — catching a
swapped/wrong-file argument regardless of what either file is named.
--test is never loaded into reference.db, only read to compute this check.

Usage:
    python -m fraud_detection_agent.build_reference_db --train train_orders.jsonl --test test_orders.jsonl --db data/reference.db
"""

import argparse
import json
import os
import sqlite3
import sys

from fraud_detection_agent.risk_bands import (
    all_amount_bands,
    all_tenure_bands,
    amount_band_bounds,
    tenure_band_bounds,
)

_SCHEMA = """
PRAGMA journal_mode=WAL;

CREATE TABLE IF NOT EXISTS training_orders (
    order_id            TEXT    PRIMARY KEY,
    transaction_amount  REAL    NOT NULL,
    account_age_days    INTEGER NOT NULL,
    transaction_hour    INTEGER NOT NULL,
    is_fraudulent       INTEGER NOT NULL   -- 0/1
);

CREATE INDEX IF NOT EXISTS idx_training_orders_amount ON training_orders(transaction_amount);
CREATE INDEX IF NOT EXISTS idx_training_orders_tenure ON training_orders(account_age_days);
CREATE INDEX IF NOT EXISTS idx_training_orders_hour   ON training_orders(transaction_hour);
"""


def init_db(db_path: str) -> sqlite3.Connection:
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(_SCHEMA)
    conn.commit()
    return conn


def _iter_training_rows(train_path: str):
    """Yield (order_id, transaction_amount, account_age_days, transaction_hour, is_fraudulent) tuples."""
    skipped = 0
    with open(train_path) as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                yield (
                    row["order_id"],
                    float(row["transaction_amount"]),
                    int(row["account_age_days"]),
                    int(row["transaction_hour"]),
                    int(row["is_fraudulent"]),
                )
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as e:
                skipped += 1
                print(f"[build_reference_db] Skipping malformed line {line_num}: {e}", file=sys.stderr)
    if skipped:
        print(f"[build_reference_db] Skipped {skipped} malformed line(s) total.", file=sys.stderr)


def _extract_order_ids(path: str) -> set:
    """Read just the order_id values out of a JSONL file (no other fields needed)."""
    ids = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ids.add(json.loads(line)["order_id"])
            except (json.JSONDecodeError, KeyError):
                continue  # malformed lines are already reported by the real loaders
    return ids


def check_no_leakage(train_path: str, test_path: str) -> None:
    """
    Content-based leakage guard: verify zero order_id overlap between the
    file about to be loaded into reference.db and the held-out test file.

    This catches the actual failure mode (wrong data ends up in
    reference.db) rather than a filename heuristic — it works even if
    --train and --test were swapped, renamed, or aren't called
    train/test_orders.jsonl at all. Raises before any write to the DB.
    """
    train_ids = _extract_order_ids(train_path)
    test_ids = _extract_order_ids(test_path)
    overlap = train_ids & test_ids
    if overlap:
        sample = sorted(overlap)[:10]
        raise ValueError(
            f"LEAKAGE GUARD TRIGGERED: {len(overlap)} order_id(s) appear in BOTH "
            f"--train ({train_path}) and --test ({test_path}), e.g. {sample}"
            f"{', ...' if len(overlap) > 10 else ''}. This usually means --train "
            f"was pointed at the wrong file (e.g. the held-out test split itself, "
            f"or --train/--test were swapped). Refusing to build reference.db — "
            f"fix the arguments and re-run."
        )
    print(
        f"[build_reference_db] Leakage check passed: 0 overlapping order_id(s) "
        f"between --train ({len(train_ids)} ids) and --test ({len(test_ids)} ids)."
    )


def load_into_db(conn: sqlite3.Connection, train_path: str) -> int:
    """Insert (or ignore, on re-run) every training row. Returns the count actually inserted."""
    before = conn.execute("SELECT COUNT(*) FROM training_orders").fetchone()[0]
    with conn:
        conn.executemany(
            """
            INSERT OR IGNORE INTO training_orders
                (order_id, transaction_amount, account_age_days, transaction_hour, is_fraudulent)
            VALUES (?, ?, ?, ?, ?)
            """,
            _iter_training_rows(train_path),
        )
    after = conn.execute("SELECT COUNT(*) FROM training_orders").fetchone()[0]
    return after - before


def _band_fraud_rate(conn: sqlite3.Connection, column: str, lo, hi) -> tuple:
    clauses, params = [], []
    if lo is not None:
        clauses.append(f"{column} >= ?")
        params.append(lo)
    if hi is not None:
        clauses.append(f"{column} < ?")
        params.append(hi)
    where = " AND ".join(clauses) if clauses else "1=1"
    n, fraud_n = conn.execute(
        f"SELECT COUNT(*), COALESCE(SUM(is_fraudulent), 0) FROM training_orders WHERE {where}",
        params,
    ).fetchone()
    return n, fraud_n


def print_summary(conn: sqlite3.Connection) -> None:
    total, fraud_total = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(is_fraudulent), 0) FROM training_orders"
    ).fetchone()
    baseline = fraud_total / total if total else 0.0

    print("=" * 60)
    print("REFERENCE DB SUMMARY")
    print("=" * 60)
    print(f"Rows loaded        : {total}")
    print(f"Overall fraud rate : {baseline:.1%} ({fraud_total}/{total})")

    print("\nAmount bands:")
    for band in all_amount_bands():
        lo, hi = amount_band_bounds(band)
        n, fraud_n = _band_fraud_rate(conn, "transaction_amount", lo, hi)
        rate = fraud_n / n if n else 0.0
        print(f"  {band:>10}: n={n:>8}  fraud_rate={rate:.1%}")

    print("\nAccount tenure bands:")
    for band in all_tenure_bands():
        lo, hi = tenure_band_bounds(band)
        n, fraud_n = _band_fraud_rate(conn, "account_age_days", lo, hi)
        rate = fraud_n / n if n else 0.0
        print(f"  {band:>10}: n={n:>8}  fraud_rate={rate:.1%}")

    print("\nTemporal windows:")
    for window, lo, hi in [("night(00-05)", 0, 6), ("day(06-23)", 6, 24)]:
        n, fraud_n = _band_fraud_rate(conn, "transaction_hour", lo, hi)
        rate = fraud_n / n if n else 0.0
        print(f"  {window:>14}: n={n:>8}  fraud_rate={rate:.1%}")

    print("=" * 60)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", default="train_orders.jsonl", help="Path to the training split JSONL (default: train_orders.jsonl).")
    parser.add_argument("--test", default=None, help="Path to the held-out test split JSONL. Used ONLY to verify zero order_id overlap with --train before writing anything to reference.db — never loaded into it. Strongly recommended; omitting it skips the leakage guard.")
    parser.add_argument("--db", default="data/reference.db", help="Output SQLite path (default: data/reference.db) -- must match tools.open_reference_db's runtime path (agent.py's REFERENCE_DB_PATH) and the Dockerfile's mount point.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.test:
        check_no_leakage(args.train, args.test)
    else:
        print(
            "[build_reference_db] WARNING: --test not provided — skipping the "
            "content-based leakage guard. Pass --test test_orders.jsonl to verify "
            "--train has zero order_id overlap with the held-out test split.",
            file=sys.stderr,
        )

    conn = init_db(args.db)
    inserted = load_into_db(conn, args.train)
    print(f"[build_reference_db] Inserted {inserted} new row(s) into {args.db} from {args.train}")
    print_summary(conn)
    conn.close()


if __name__ == "__main__":
    main()
