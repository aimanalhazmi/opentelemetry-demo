#!/usr/bin/env python3
"""
run_local.py — run the fraud detection agent on two mock orders (one clear
fraud, one clear legit) through the full ReAct loop. No Kafka or Kubernetes
required.

Usage:
    # Option 1: .env file
    echo "GEMINI_API_KEY=your-key" > .env
    python -m fraud_detection_agent.run_local

    # Option 2: inline
    GEMINI_API_KEY=your-key python -m fraud_detection_agent.run_local

    # Against DeepInfra instead of Gemini (see llm_backends.py):
    FRAUD_LLM_PROVIDER=deepinfra DEEPINFRA_API_KEY=your-key python -m fraud_detection_agent.run_local

    # Clean up the test DB afterwards
    rm -f fraud_test_reference.db*

Scenario:
    A small, statistically representative SYNTHETIC training set (NOT the
    real dataset — see adapt_shared_split.py / build_reference_db.py for
    the real pipeline, which builds reference.db from the fraud-shared
    branch's canonical train.jsonl) is generated in-memory and loaded into
    a throwaway reference.db, so the four tools have something to query.
    Correlations roughly match the profile documented in the redesign spec
    (§0): higher amounts, newer accounts, and night-time transactions each
    raise fraud rate independently, and new-account + high-amount
    compounds sharply.

    Two mock orders are then run through the full agent loop:
      - a clear-fraud case: a 5-day-old account, a $1500 purchase, at 3am
      - a clear-legit case: a 400-day-old account, a $40 purchase, at 2pm
"""

import json
import os
import random
import sys
import tempfile
import time

os.environ.setdefault("REFERENCE_DB_PATH", "./fraud_test_reference.db")

from dotenv import load_dotenv

load_dotenv()

_PROVIDER = os.environ.get("FRAUD_LLM_PROVIDER", "gemini").strip().lower()
_REQUIRED_KEY = {"gemini": "GEMINI_API_KEY", "deepinfra": "DEEPINFRA_API_KEY"}.get(_PROVIDER)
if _REQUIRED_KEY and not os.environ.get(_REQUIRED_KEY):
    sys.exit(
        f"Error: {_REQUIRED_KEY} is not set (FRAUD_LLM_PROVIDER={_PROVIDER}).\n"
        "Add it to a .env file or export it before running."
    )

from fraud_detection_agent import demo_pb2
from fraud_detection_agent.agent import REFERENCE_DB_PATH, analyze_order
from fraud_detection_agent.build_reference_db import init_db as init_reference_db
from fraud_detection_agent.build_reference_db import load_into_db, print_summary
from fraud_detection_agent.llm_backends import make_backend
from fraud_detection_agent.tools import open_reference_db


# ---------------------------------------------------------------------------
# Synthetic training data — NOT the real dataset, just enough structure for
# the four tools to return meaningful (non-empty, non-trivial) numbers.
# ---------------------------------------------------------------------------

def _seed_synthetic_training_rows(seed: int = 42) -> list:
    rng = random.Random(seed)

    amount_reps = {
        "<50": 30, "50-99": 75, "100-199": 150,
        "200-499": 350, "500-999": 750, "1000+": 1500,
    }
    tenure_reps = {"<7d": 3, "7-29d": 15, "30-89d": 60, "90-179d": 135, "180d+": 300}
    hour_reps = {"night": [1, 2, 3], "day": [10, 14, 20]}
    new_account_bands = ("<7d", "7-29d")

    rows = []
    order_num = 0
    for a_band, amount in amount_reps.items():
        for t_band, age in tenure_reps.items():
            for window, hours in hour_reps.items():
                for _ in range(15):  # 15 rows per (amount x tenure x hour-window) cell
                    hour = rng.choice(hours)
                    amt = round(amount * rng.uniform(0.9, 1.1), 2)
                    age_d = max(0, int(age * rng.uniform(0.8, 1.2)))

                    p = 0.03  # baseline, roughly matching the real dataset's ~5%
                    if a_band == "500-999":
                        p = 0.15
                    if a_band == "1000+":
                        p = 0.55
                    if t_band in new_account_bands:
                        p = max(p, 0.20)
                    if window == "night":
                        p = max(p, 0.10)
                    if t_band in new_account_bands and a_band == "1000+":
                        p = 0.87  # documented interaction (redesign spec §0)

                    order_num += 1
                    rows.append({
                        "order_id":           f"seed-train-{order_num:05d}",
                        "transaction_amount": amt,
                        "account_age_days":   age_d,
                        "transaction_hour":   hour,
                        "is_fraudulent":      1 if rng.random() < p else 0,
                    })
    return rows


def _build_seeded_reference_db(db_path: str) -> None:
    rows = _seed_synthetic_training_rows()
    with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
        train_path = f.name

    try:
        conn = init_reference_db(db_path)
        inserted = load_into_db(conn, train_path)
        print(f"[setup] Seeded {inserted} synthetic training row(s) into {db_path}")
        print_summary(conn)
        conn.close()
    finally:
        os.unlink(train_path)


# ---------------------------------------------------------------------------
# Mock orders
# ---------------------------------------------------------------------------

def _make_order(order_id: str, transaction_amount: float, account_age_days: int, transaction_hour: int) -> demo_pb2.OrderResult:
    return demo_pb2.OrderResult(
        order_id=order_id,
        transaction_amount=transaction_amount,
        account_age_days=account_age_days,
        transaction_hour=transaction_hour,
    )


MOCK_ORDERS = [
    {
        "label":       "clear-fraud",
        "description": "5-day-old account, $1500 purchase, 3am — new account + high amount at night",
        "order":       _make_order("mock-fraud-001", transaction_amount=1500.00, account_age_days=5, transaction_hour=3),
    },
    {
        "label":       "clear-legit",
        "description": "400-day-old account, $40 purchase, 2pm — established account, low amount, daytime",
        "order":       _make_order("mock-legit-001", transaction_amount=40.00, account_age_days=400, transaction_hour=14),
    },
]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("FRAUD DETECTION AGENT — LOCAL TEST RUN")
    print("=" * 60)
    print(f"Reference DB: {REFERENCE_DB_PATH}\n")

    _build_seeded_reference_db(REFERENCE_DB_PATH)

    conn    = open_reference_db(REFERENCE_DB_PATH)
    backend = make_backend()
    print(f"Provider: {backend.name}  Model: {backend.model}\n")

    all_correct = True
    for case in MOCK_ORDERS:
        order = case["order"]
        print("\n" + "-" * 60)
        print(f"CASE: {case['label']} — {case['description']}")
        print(f"  order_id={order.order_id}  amount=${order.transaction_amount:,.2f}  "
              f"account_age={order.account_age_days}d  hour={order.transaction_hour}")
        print("-" * 60)

        t0 = time.time()
        verdict = analyze_order(backend, conn, order)
        elapsed = round(time.time() - t0, 2)

        print(json.dumps(verdict, indent=2))
        print(f"Elapsed: {elapsed}s")

        expected_fraud = case["label"] == "clear-fraud"
        if verdict.get("status") == "inconclusive":
            status = "INCONCLUSIVE"
            all_correct = False
            print(f"Expected is_fraudulent={expected_fraud}, got INCONCLUSIVE -> {status}")
        else:
            got_fraud = bool(verdict.get("is_fraudulent"))
            status = "MATCH" if got_fraud == expected_fraud else "MISMATCH"
            if status == "MISMATCH":
                all_correct = False
            print(f"Expected is_fraudulent={expected_fraud}, got {got_fraud} -> {status}")

    conn.close()

    print("\n" + "=" * 60)
    print("ALL CASES MATCHED EXPECTATIONS" if all_correct else "SOME CASES DID NOT MATCH EXPECTATIONS")
    print("=" * 60)


if __name__ == "__main__":
    main()
