#!/usr/bin/env python3
"""
run_evaluation.py — concurrent evaluation runner for AgentDetector.

fraud_shared.benchmark.benchmark() scores every detector with a plain
sequential dict comprehension (one detector.score(record) call at a
time). That's fine for cheap mechanisms, but AgentDetector.score() drives
a multi-round LLM ReAct loop (~15-25s/order) -- at the full 125,000-order
test split, running that sequentially is on the order of weeks of
wall-clock, not a usable evaluation. This is the concurrent replacement
for THIS detector specifically: same fraud_shared loader/scorer as
every other approach, but records are scored through a bounded thread
pool instead of one at a time.

The default concurrency (10) is not a guess -- it's the level validated
in testing as the only one with no measurable degradation in error rate
or latency. 25 and 50 were both tried and rejected: 25 showed a
statistically significant spike in the model's empty-completion failure
rate (54% vs a ~25% baseline), and 50 showed latency roughly doubling
with no throughput gain (a classic saturated-capacity signature). Raising
this needs new evidence from a real test at that level, not just
changing the number -- see AgentDetector/llm_backends.py's history for
that testing.

Usage:
    # Default: a stratified sample of 5000 records, not the full file --
    # split into fraud/legit pools first, then draw from each in proportion
    # to the file's true fraud rate, so the sample's rate matches by
    # construction rather than by chance. Fixed default seed (42) makes the
    # draw reproducible; override with --seed if you need a different one.
    uv run python -m fraud_detection_agent.run_evaluation --test path/to/test.jsonl

    # Different sample size:
    uv run python -m fraud_detection_agent.run_evaluation --test test.jsonl --limit 200
    uv run python -m fraud_detection_agent.run_evaluation --test test.jsonl --limit 200 --seed 7

    # Full file, no sampling (--limit 0) -- ~36h at concurrency 10 on the
    # full 125,000-order fraud-shared test split:
    uv run python -m fraud_detection_agent.run_evaluation --test test.jsonl --limit 0

    # Override concurrency (CLI wins over the env var; only do this with
    # fresh evidence it's safe -- see the module docstring above):
    uv run python -m fraud_detection_agent.run_evaluation --test test.jsonl --concurrency 20
    AGENT_EVAL_CONCURRENCY=20 uv run python -m fraud_detection_agent.run_evaluation --test test.jsonl

    # Save the JSON report alongside the printed one:
    uv run python -m fraud_detection_agent.run_evaluation --test test.jsonl --output report.json
"""
import argparse
import json
import math
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from dotenv import load_dotenv

load_dotenv()

# AgentDetector defaults to deepinfra (not gemini) when FRAUD_LLM_PROVIDER is unset
# -- see detector.py -- so the upfront key check below mirrors that default
# rather than assuming gemini, matching what will actually be used.
_PROVIDER = os.environ.get("FRAUD_LLM_PROVIDER", "deepinfra").strip().lower()
_REQUIRED_KEY = {"gemini": "GEMINI_API_KEY", "deepinfra": "DEEPINFRA_API_KEY"}.get(_PROVIDER)
if _REQUIRED_KEY and not os.environ.get(_REQUIRED_KEY):
    sys.exit(
        f"Error: {_REQUIRED_KEY} is not set (FRAUD_LLM_PROVIDER={_PROVIDER}).\n"
        "Add it to a .env file or export it before running."
    )

from fraud_shared.loader import loadLabels, loadRecords
from fraud_shared.scorer import printReport, score

from fraud_detection_agent.detector import AgentDetector

DEFAULT_CONCURRENCY = 10          # validated safe level -- see module docstring
DEFAULT_SEED = 42                 # fixed default so --limit draws are reproducible
DEFAULT_LIMIT = 5000              # representative sample: ~1.5h/~$2 vs ~36h/full cost for all 125k
ROLLING_WINDOW = 15
KILL_SWITCH_RATE_LIMIT_RATE = 0.34   # >=34% of the last ROLLING_WINDOW outcomes rate-limited -> stop
KILL_SWITCH_SQLITE_ERRORS = 1        # any sqlite error at all -> stop immediately, this should never happen


def _classify(decision) -> str:
    """Classify a Decision's outcome for the kill-switch and diagnostics,
    from decision.reason text. This never affects scoring itself --
    AgentDetector already maps every outcome (success, inconclusive,
    error) to a real isFraud value; this is purely for live monitoring."""
    reason = (decision.reason or "").lower()
    if "429" in reason or ("rate" in reason and "limit" in reason):
        return "rate_limited"
    if "sqlite3" in reason or "database is locked" in reason or "operationalerror" in reason:
        return "sqlite_error"
    if "inconclusive" in reason:
        return "inconclusive"
    if reason.startswith("agent detector failed"):
        return "other_error"
    return "success"


class KillSwitch:
    """Rolling-window error-rate monitor, same logic used in the
    concurrency-level validation testing. Stops new dispatch (does not
    cancel in-flight work) if rate-limit or SQLite errors spike -- a real
    evaluation run should fail loudly and stop, not silently degrade into
    a wall of errors."""

    def __init__(self, window: int, rate_limit_threshold: float, sqlite_error_threshold: int):
        self.window = window
        self.rate_limit_threshold = rate_limit_threshold
        self.sqlite_error_threshold = sqlite_error_threshold
        self._outcomes: list[str] = []
        self._sqlite_error_count = 0
        self._lock = threading.Lock()
        self.stop_event = threading.Event()
        self.trip_reason = None

    def record(self, outcome: str) -> None:
        with self._lock:
            self._outcomes.append(outcome)
            if len(self._outcomes) > self.window:
                self._outcomes.pop(0)
            if outcome == "sqlite_error":
                self._sqlite_error_count += 1

            if self._sqlite_error_count >= self.sqlite_error_threshold:
                self._trip(f"SQLite error detected ({self._sqlite_error_count}) -- "
                           f"this should never happen, stopping to investigate")
                return

            if len(self._outcomes) >= self.window:
                rate = self._outcomes.count("rate_limited") / len(self._outcomes)
                if rate >= self.rate_limit_threshold:
                    self._trip(f"rate-limit error rate in last {self.window} = {rate:.0%}")

    def _trip(self, reason: str) -> None:
        if not self.stop_event.is_set():
            self.trip_reason = reason
            self.stop_event.set()
            print(f"[kill-switch] TRIPPED: {reason} -- no new orders will be dispatched", flush=True)


def _stratified_sample(records: list, labels: dict, limit: int, seed: int) -> list:
    """Draw `limit` records so the sample's fraud rate matches the full
    file's true rate by construction, not by chance -- fraud_shared's own
    loadRecords(limit=N) just takes the first N lines, which for a file
    ordered arbitrarily w.r.t. label can land anywhere from 0% to well
    above the true rate depending on limit and luck.

    Splits into fraud/legit pools, draws round(limit * true_rate) from the
    fraud pool and the rest from the legit pool, with a fixed seed so the
    same --limit always draws the same records. Warns (but still proceeds)
    if limit is so small that the expected fraud count in the sample is
    under 1 -- roughly limit < 1/true_rate, ~20 at fraud-shared's real
    ~5% rate -- since no integer draw can proportionally represent a rate
    that low at that sample size.
    """
    fraud_pool = [r for r in records if labels.get(r["order_id"]) == 1]
    legit_pool = [r for r in records if labels.get(r["order_id"]) == 0]
    total = len(fraud_pool) + len(legit_pool)
    true_rate = len(fraud_pool) / total if total else 0.0

    expected_fraud = limit * true_rate
    if expected_fraud < 1:
        min_limit = math.ceil(1 / true_rate) if true_rate else limit
        print(
            f"[run_evaluation] WARNING: --limit {limit} is too small for stratified "
            f"sampling to be meaningful at this file's true fraud rate ({true_rate:.1%}) -- "
            f"expected fraud count in the sample is only {expected_fraud:.2f}. The drawn "
            f"sample's fraud rate will not reliably match the full file's; use "
            f"--limit {min_limit}+ for that.",
            flush=True,
        )

    n_fraud = round(expected_fraud)
    n_legit = limit - n_fraud

    rng = random.Random(seed)
    sample = rng.sample(fraud_pool, n_fraud) + rng.sample(legit_pool, n_legit)
    rng.shuffle(sample)

    sample_rate = n_fraud / limit if limit else 0.0
    print(
        f"[run_evaluation] Stratified sample: {n_fraud} fraud + {n_legit} legit "
        f"(rate={sample_rate:.1%}, true rate={true_rate:.1%}, seed={seed})",
        flush=True,
    )
    return sample


def run_evaluation(test_path: str, concurrency: int, limit: int | None, seed: int, output: str | None) -> dict:
    all_labels = loadLabels(test_path)
    all_records = list(loadRecords(test_path))
    print(f"[run_evaluation] Loaded {len(all_records)} record(s) from {test_path}", flush=True)

    if limit is not None:
        records = _stratified_sample(all_records, all_labels, limit, seed)
        labels = {r["order_id"]: all_labels[r["order_id"]] for r in records}
    else:
        records, labels = all_records, all_labels

    print(f"[run_evaluation] Concurrency: {concurrency}", flush=True)

    detector = AgentDetector()  # defaults to DeepInfra/gpt-oss-120b unless FRAUD_LLM_PROVIDER overrides it
    kill_switch = KillSwitch(ROLLING_WINDOW, KILL_SWITCH_RATE_LIMIT_RATE, KILL_SWITCH_SQLITE_ERRORS)

    predictions: dict = {}
    diagnostics = {"success": 0, "inconclusive": 0, "rate_limited": 0, "sqlite_error": 0, "other_error": 0}
    diag_lock = threading.Lock()
    n_done = 0
    done_lock = threading.Lock()
    t_start = time.time()

    def process(record: dict):
        if kill_switch.stop_event.is_set():
            return None
        decision = detector.score(record)
        outcome = _classify(decision)
        kill_switch.record(outcome)
        with diag_lock:
            diagnostics[outcome] += 1
        return record["order_id"], decision

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(process, r) for r in records]
        for fut in as_completed(futures):
            result = fut.result()
            if result is None:
                continue
            order_id, decision = result
            predictions[order_id] = decision.isFraud
            with done_lock:
                n_done += 1
                if n_done % 50 == 0 or n_done == len(records):
                    elapsed = time.time() - t_start
                    print(f"[run_evaluation] {n_done}/{len(records)} done "
                          f"({n_done / elapsed * 60:.1f} orders/min) diagnostics={diagnostics}", flush=True)

    elapsed = time.time() - t_start
    # detector.close() isn't called here: each pool thread holds its own
    # reference.db connection (see detector.py), close() only affects the
    # calling thread's; process exit reclaims the rest, which is fine for
    # a one-shot batch run like this.

    if kill_switch.stop_event.is_set():
        print(f"\n[run_evaluation] STOPPED EARLY: {kill_switch.trip_reason}", flush=True)
        print(f"[run_evaluation] Scored {len(predictions)}/{len(records)} before stopping.", flush=True)

    report = score(predictions, labels)
    # Flattened into scalar diagnostics_<outcome> fields (not a nested dict) so this
    # report can be passed straight into fraud_shared.benchmark.printComparison()
    # alongside other detectors' reports -- printComparison formats every non-core
    # key with `{value:>10}`, which raises TypeError on a dict value. Flattening
    # keeps every count (nothing is dropped), just reshaped to match the same
    # scalar-extra-key convention the ML detector's pr_auc/roc_auc already use.
    for outcome, count in diagnostics.items():
        report[f"diagnostics_{outcome}"] = count
    report["elapsed_seconds"] = round(elapsed, 1)
    report["orders_per_minute"] = round(len(predictions) / elapsed * 60, 1) if elapsed else 0.0
    report["stopped_early"] = kill_switch.stop_event.is_set()
    report["stop_reason"] = kill_switch.trip_reason

    printReport(report, name="agent")

    if output:
        # Wrapped as {detector_name: report}, matching fraud_shared.benchmark.benchmark()'s
        # {name: report} shape -- so a colleague comparing mechanisms can load this file
        # and the ML/rule benchmark() output the same way, no unwrapping special-case needed.
        with open(output, "w") as f:
            json.dump({detector.name: report}, f, indent=2)
        print(f"[run_evaluation] Wrote report to {output}", flush=True)

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test", required=True, help="Path to a fraud-shared-format test split JSONL file.")
    parser.add_argument(
        "--concurrency", type=int, default=None,
        help=f"Concurrent orders in flight (default: {DEFAULT_CONCURRENCY}, or $AGENT_EVAL_CONCURRENCY if "
             f"set). 10 is the only level validated with no measurable degradation -- see the module "
             f"docstring before raising this.",
    )
    parser.add_argument(
        "--limit", type=int, default=DEFAULT_LIMIT,
        help=f"Score a stratified sample of N records instead of the full file (default: "
             f"{DEFAULT_LIMIT}): split into fraud/legit pools first, then draw from each in "
             f"proportion to the file's true fraud rate, so the sample's rate matches by "
             f"construction, not by chance. Pass --limit 0 to score the full file with no "
             f"sampling.",
    )
    parser.add_argument(
        "--seed", type=int, default=DEFAULT_SEED,
        help=f"Random seed for the --limit sample (default: {DEFAULT_SEED}, fixed for reproducibility).",
    )
    parser.add_argument("--output", default=None, help="Write the JSON report to this path in addition to printing it.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    concurrency = args.concurrency or int(os.environ.get("AGENT_EVAL_CONCURRENCY", DEFAULT_CONCURRENCY))
    limit = None if args.limit == 0 else args.limit
    run_evaluation(args.test, concurrency, limit, args.seed, args.output)


if __name__ == "__main__":
    main()
