#!/usr/bin/env python3
"""
detector.py — Detector-compatible wrapper around the ReAct fraud agent.

Implements fraud_shared.contracts.Detector.score(record) -> Decision so this
agent can run through fraud_shared.benchmark.benchmark() alongside the rule
engine, XGBoost, and plain-LLM approaches, once merged into `benchmarking`.
Not wired into fraud-agent-core's own Kafka runtime (agent.py's run()) --
this is purely the benchmark-harness adapter.

Two distinct mapping steps happen in score(), not one:
  1. fraud_shared.loader.loadRecords() (what fraud_shared.benchmark.benchmark()
     actually calls) hands score() a record straight off fraud-shared's
     native test.jsonl -- "amount"/"m_account_age_days" field names, label
     already stripped. This is NOT the schema adapt_shared_split.py
     produces: that script's output is for the static files
     build_reference_db.py/inject_capture.py consume and always carries a
     label, which loadRecords() deliberately never includes (see its
     docstring -- a mechanism must never see the answer). _to_agent_schema()
     below mirrors adapt_shared_split.py's rename-only field mapping;
     keep the two in sync if fraud-shared's schema ever changes.
  2. inject_capture.py's json_order_to_proto turns our schema into the
     OrderResult proto agent.analyze_order() expects -- reused as-is, same
     mapping point inject_capture.py already uses, not reimplemented here.
"""

import sqlite3
import threading

from fraud_shared.contracts import Decision, Detector

from fraud_detection_agent.agent import REFERENCE_DB_PATH, analyze_order
from fraud_detection_agent.inject_capture import json_order_to_proto
from fraud_detection_agent.llm_backends import make_backend
from fraud_detection_agent.tools import open_reference_db

# Rename-only fields between fraud-shared's native schema and ours
# (order_id/transaction_hour are already spelled the same in both).
# Source of truth for this mapping: adapt_shared_split.py.
_FIELD_RENAMES = {"amount": "transaction_amount", "m_account_age_days": "account_age_days"}

# agent.py's verdict carries a categorical confidence (low/medium/high);
# Decision wants a float. Fixed, documented mapping -- not a calibrated
# probability, the agent never produces one.
_CONFIDENCE_TO_FLOAT = {"low": 0.34, "medium": 0.67, "high": 1.0}


def _to_agent_schema(record: dict) -> dict:
    """Rename fraud-shared's native field names to what json_order_to_proto expects."""
    renamed = dict(record)
    for src, dst in _FIELD_RENAMES.items():
        if src in renamed:
            renamed[dst] = renamed.pop(src)
    return renamed


class AgentDetector(Detector):
    """Wraps agent.analyze_order() behind the shared Detector interface."""

    name = "agent"

    def __init__(self, db_path: str | None = None, api_key: str | None = None, provider: str | None = None):
        # No I/O here -- factory() (bare AgentDetector()) must never fail.
        # backend/conn are opened lazily on first score() call, matching
        # MLDetector's lazy model load.
        self.db_path = db_path
        self.api_key = api_key
        self.provider = provider
        self.backend = None
        self._backend_lock = threading.Lock()
        # sqlite3.Connection objects are not safe to share across threads for
        # concurrent use -- check_same_thread=False (set by open_reference_db)
        # only disables Python's same-thread assertion, it does not make one
        # connection safe for concurrent queries from multiple threads. Each
        # thread gets its own connection to the same read-only file instead;
        # SQLite itself handles multiple independent readers on one file fine.
        # The network backend (openai/genai HTTP clients) IS safe to share
        # across threads, so only the connection is thread-local.
        self._local = threading.local()

    def _ensure_ready(self) -> sqlite3.Connection:
        """Open the LLM backend (once, shared) and this thread's reference.db
        connection (once per thread) on first use. Left for score()'s
        try/except to catch -- a missing API key or an unopenable reference.db
        becomes a graceful error Decision from score(), not an exception from
        construction."""
        if self.backend is None:
            with self._backend_lock:
                if self.backend is None:  # re-check: another thread may have won the race
                    # default="deepinfra": Gemini's daily quota makes it
                    # unusable for real batch evaluation, so an unset
                    # FRAUD_LLM_PROVIDER should not silently pick a provider that
                    # can't sustain this workload. Gemini stays fully
                    # available via an explicit provider= or FRAUD_LLM_PROVIDER=gemini.
                    self.backend = make_backend(self.provider, self.api_key, default="deepinfra")
        if not hasattr(self._local, "conn"):
            self._local.conn = open_reference_db(self.db_path or REFERENCE_DB_PATH)
        return self._local.conn

    def score(self, record: dict) -> Decision:
        """Score one fraud-shared test-split record. Never raises -- a single
        bad or unreachable record (e.g. a quota error, which agent.py's own
        retry logic doesn't cover for 429s) must not abort a benchmark run
        over the rest of the test set. Safe to call concurrently from
        multiple threads on the same AgentDetector instance."""
        order_id = record.get("order_id", "")
        try:
            conn = self._ensure_ready()
            print(f"agent detector: provider={self.backend.name} model={self.backend.model} order={order_id}", flush=True)
            proto_order = json_order_to_proto(_to_agent_schema(record))
            verdict = analyze_order(self.backend, conn, proto_order)

            reason = verdict.get("reason", "")
            if verdict.get("status") == "inconclusive":
                # The shared Decision contract has no "abstain" state -- isFraud
                # must be a bool. An inconclusive verdict is NOT a confident
                # "not fraudulent" (bool(None) would silently say so) -- flag it
                # for review instead, matching the domain convention that an
                # uncertain outcome should route to a human, not get waved
                # through. The reason prefix makes this visible in benchmark
                # output rather than looking like a real fraud judgment.
                is_fraud = True
                reason = f"INCONCLUSIVE (flagged for review, not a fraud determination): {reason}"
            else:
                is_fraud = bool(verdict.get("is_fraudulent", False))

            return Decision(
                orderId=verdict.get("order_id", order_id),
                isFraud=is_fraud,
                confidence=_CONFIDENCE_TO_FLOAT.get(verdict.get("confidence"), 0.0),
                reason=reason,
                detector=self.name,
            )
        except Exception as e:
            return Decision(
                orderId=order_id,
                isFraud=False,
                confidence=0.0,
                reason=f"agent detector failed: {e}",
                detector=self.name,
            )

    def close(self) -> None:
        """Close the calling thread's reference.db connection. In a
        multi-threaded run this only closes the connection for whichever
        thread calls close() -- for a batch/scale-test harness that's fine,
        since process exit reclaims every other thread's file handle;
        call this from each worker thread if you need eager cleanup instead."""
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            conn.close()
            del self._local.conn
