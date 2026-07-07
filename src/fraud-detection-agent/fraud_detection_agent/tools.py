import sqlite3

from google.genai import types

from fraud_detection_agent.risk_bands import (
    amount_band,
    amount_band_bounds,
    hour_window,
    hour_window_bounds,
    tenure_band,
    tenure_band_bounds,
)

# ---------------------------------------------------------------------------
# reference.db connection
# ---------------------------------------------------------------------------

def open_reference_db(db_path: str) -> sqlite3.Connection:
    """
    Open reference.db strictly read-only.

    This is enforced at the SQLite level, not just by convention: the whole
    evaluation design depends on nothing ever writing to this file at
    runtime (it's built once, offline, from the training split only — see
    the redesign spec §2/§3). mode=ro also means a missing file fails loudly
    here instead of silently creating an empty writable DB.
    """
    uri = f"file:{db_path}?mode=ro"
    return sqlite3.connect(uri, uri=True, check_same_thread=False)


# ---------------------------------------------------------------------------
# Shared query helpers
# ---------------------------------------------------------------------------

# Baseline (overall) fraud rate is identical across every tool call for the
# life of the process — reference.db never changes at runtime — so it's
# cached per connection instead of re-scanning ~1M+ rows on every call.
_baseline_cache: dict = {}


def _baseline_fraud_rate(conn: sqlite3.Connection) -> tuple:
    """Return (total_rows, fraud_rows) for the whole training_orders table."""
    key = id(conn)
    if key not in _baseline_cache:
        _baseline_cache[key] = conn.execute(
            "SELECT COUNT(*), COALESCE(SUM(is_fraudulent), 0) FROM training_orders"
        ).fetchone()
    return _baseline_cache[key]


def _band_counts(conn: sqlite3.Connection, column: str, lo, hi) -> tuple:
    """Return (n, fraud_n) for rows where lo <= column < hi (either bound optional)."""
    clauses, params = [], []
    if lo is not None:
        clauses.append(f"{column} >= ?")
        params.append(lo)
    if hi is not None:
        clauses.append(f"{column} < ?")
        params.append(hi)
    where = " AND ".join(clauses) if clauses else "1=1"
    return conn.execute(
        f"SELECT COUNT(*), COALESCE(SUM(is_fraudulent), 0) FROM training_orders WHERE {where}",
        params,
    ).fetchone()


# ---------------------------------------------------------------------------
# Tool 1: get_amount_risk_profile
# ---------------------------------------------------------------------------

def get_amount_risk_profile(conn: sqlite3.Connection, transaction_amount: float) -> dict:
    """
    Empirical fraud-rate context for a transaction amount: which historical
    amount band it falls into, that band's observed fraud rate vs the
    overall baseline, and the amount's percentile within the training
    distribution. Band edges are retrieval buckets for this lookup, not a
    decision rule.
    """
    amount = float(transaction_amount)
    band = amount_band(amount)
    lo, hi = amount_band_bounds(band)

    n_in_band, fraud_in_band = _band_counts(conn, "transaction_amount", lo, hi)
    total, fraud_total = _baseline_fraud_rate(conn)
    count_le = conn.execute(
        "SELECT COUNT(*) FROM training_orders WHERE transaction_amount <= ?",
        (amount,),
    ).fetchone()[0]

    return {
        "status":              "ok",
        "amount":              amount,
        "band":                band,
        "percentile":          round(count_le / total, 3) if total else None,
        "band_fraud_rate":     round(fraud_in_band / n_in_band, 3) if n_in_band else None,
        "baseline_fraud_rate": round(fraud_total / total, 3) if total else None,
        "n_in_band":           n_in_band,
    }


# ---------------------------------------------------------------------------
# Tool 2: get_account_tenure_risk
# ---------------------------------------------------------------------------

def get_account_tenure_risk(conn: sqlite3.Connection, account_age_days: int) -> dict:
    """
    Empirical fraud-rate context for account tenure: which tenure band this
    account falls into, that band's fraud rate vs baseline, and the ratio
    between the two. Band edges are retrieval buckets for this lookup, not
    a decision rule.
    """
    age = int(account_age_days)
    band = tenure_band(age)
    lo, hi = tenure_band_bounds(band)

    n_in_band, fraud_in_band = _band_counts(conn, "account_age_days", lo, hi)
    total, fraud_total = _baseline_fraud_rate(conn)

    band_rate = fraud_in_band / n_in_band if n_in_band else None
    baseline_rate = fraud_total / total if total else None
    ratio = round(band_rate / baseline_rate, 2) if band_rate is not None and baseline_rate else None

    return {
        "status":                 "ok",
        "account_age_days":       age,
        "band":                   band,
        "band_fraud_rate":        round(band_rate, 3) if band_rate is not None else None,
        "baseline_fraud_rate":    round(baseline_rate, 3) if baseline_rate is not None else None,
        "risk_ratio_vs_baseline": ratio,
        "n_in_band":              n_in_band,
    }


# ---------------------------------------------------------------------------
# Tool 3: get_temporal_risk
# ---------------------------------------------------------------------------

def get_temporal_risk(conn: sqlite3.Connection, transaction_hour: int) -> dict:
    """
    Empirical fraud-rate context for the hour of day a transaction occurred:
    night (00-05) vs day (06-23) window fraud rate vs baseline.
    """
    hour = int(transaction_hour)
    window = hour_window(hour)
    lo, hi = hour_window_bounds(window)  # inclusive bounds

    n_in_window, fraud_in_window = conn.execute(
        "SELECT COUNT(*), COALESCE(SUM(is_fraudulent), 0) FROM training_orders "
        "WHERE transaction_hour BETWEEN ? AND ?",
        (lo, hi),
    ).fetchone()
    total, fraud_total = _baseline_fraud_rate(conn)

    return {
        "status":              "ok",
        "transaction_hour":    hour,
        "window":              window,
        "window_fraud_rate":   round(fraud_in_window / n_in_window, 3) if n_in_window else None,
        "baseline_fraud_rate": round(fraud_total / total, 3) if total else None,
        "n_in_window":         n_in_window,
    }


# ---------------------------------------------------------------------------
# Tool 4: find_similar_orders
# ---------------------------------------------------------------------------

_MIN_PRECEDENTS_FOR_CONFIDENCE = 3


def find_similar_orders(
    conn: sqlite3.Connection,
    transaction_amount: float,
    account_age_days: int,
    transaction_hour: int,
    limit: int = 10,
) -> dict:
    """
    Case-based precedent retrieval: find training orders similar across all
    three signals and report how those precedents were actually labelled —
    a verification step against real history rather than pure aggregate
    statistics.

    "Similar" is defined as: same amount band, same tenure band, same hour
    window (night/day) — the same bucketing used by the three calibration
    tools, rather than a separate distance metric, so "similar" means the
    same thing everywhere in this agent.
    """
    limit = max(1, min(int(limit), 25))
    amount = float(transaction_amount)
    age = int(account_age_days)
    hour = int(transaction_hour)

    a_band = amount_band(amount)
    a_lo, a_hi = amount_band_bounds(a_band)
    t_band = tenure_band(age)
    t_lo, t_hi = tenure_band_bounds(t_band)
    window = hour_window(hour)
    h_lo, h_hi = hour_window_bounds(window)

    clauses = ["transaction_hour BETWEEN ? AND ?"]
    params = [h_lo, h_hi]
    if a_lo is not None:
        clauses.append("transaction_amount >= ?")
        params.append(a_lo)
    if a_hi is not None:
        clauses.append("transaction_amount < ?")
        params.append(a_hi)
    if t_lo is not None:
        clauses.append("account_age_days >= ?")
        params.append(t_lo)
    if t_hi is not None:
        clauses.append("account_age_days < ?")
        params.append(t_hi)
    where = " AND ".join(clauses)

    rows = conn.execute(
        f"""
        SELECT transaction_amount, account_age_days, transaction_hour, is_fraudulent
        FROM   training_orders
        WHERE  {where}
        LIMIT  ?
        """,
        params + [limit],
    ).fetchall()

    n_similar = len(rows)
    fraud_count = sum(r[3] for r in rows)

    result = {
        "status":             "ok",
        "n_similar":          n_similar,
        "similar_fraud_rate": round(fraud_count / n_similar, 3) if n_similar else None,
        "examples": [
            {
                "transaction_amount": amt,
                "account_age_days":   age_d,
                "transaction_hour":   hr,
                "is_fraudulent":      is_f,
            }
            for amt, age_d, hr, is_f in rows[:3]
        ],
        "matched_on": {"amount_band": a_band, "tenure_band": t_band, "hour_window": window},
    }
    if n_similar < _MIN_PRECEDENTS_FOR_CONFIDENCE:
        result["note"] = (
            f"Only {n_similar} precedent(s) found matching this amount/tenure/hour "
            f"combination — treat this evidence as weak."
        )
    return result


# ---------------------------------------------------------------------------
# Dispatcher — called by the agent loop
# ---------------------------------------------------------------------------

def dispatch(name: str, args: dict, *, conn: sqlite3.Connection) -> dict:
    """
    Route a tool call by name to the correct implementation.

    Any exception raised by a tool (bad args from the model, a transient
    SQLite error, etc.) is caught here and turned into a structured error
    response instead of propagating — a single failed tool call should not
    abort the rest of the agentic loop for this order.
    """
    try:
        if name == "get_amount_risk_profile":
            return get_amount_risk_profile(conn, **args)
        if name == "get_account_tenure_risk":
            return get_account_tenure_risk(conn, **args)
        if name == "get_temporal_risk":
            return get_temporal_risk(conn, **args)
        if name == "find_similar_orders":
            return find_similar_orders(conn, **args)
        return {"status": "error", "error": f"Unknown tool: {name}"}
    except Exception as e:
        print(
            f"[tools] Tool '{name}' raised {type(e).__name__}: {e} (args={args})",
            flush=True,
        )
        return {"status": "error", "error": f"Tool '{name}' failed: {e}"}


# ---------------------------------------------------------------------------
# Tool schemas — single source of truth, provider-neutral (plain JSON
# Schema). Gemini's typed TOOL_DECLARATIONS and the OpenAI-compatible
# OPENAI_TOOL_SCHEMAS (used by the DeepInfra backend) are both derived from
# this list below, so the two providers can never silently drift apart on
# what a tool is named, what it does, or what arguments it takes.
# ---------------------------------------------------------------------------

_TOOL_SCHEMAS = [
    {
        "name": "get_amount_risk_profile",
        "description": (
            "Returns the empirical fraud rate for the transaction amount's historical "
            "band, its percentile in the training distribution, and the baseline fraud "
            "rate for comparison. Ground any claim about amount risk in these fetched "
            "numbers rather than intuition."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "transaction_amount": {
                    "type": "number",
                    "description": "The order's transaction amount in USD.",
                },
            },
            "required": ["transaction_amount"],
        },
    },
    {
        "name": "get_account_tenure_risk",
        "description": (
            "Returns the empirical fraud rate for the account's age band, the baseline "
            "fraud rate, and the risk ratio between them. Ground any claim about account "
            "age risk in these fetched numbers rather than intuition."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "account_age_days": {
                    "type": "integer",
                    "description": "Age of the account in days at the time of this order.",
                },
            },
            "required": ["account_age_days"],
        },
    },
    {
        "name": "get_temporal_risk",
        "description": (
            "Returns the empirical fraud rate for the order's time-of-day window "
            "(night 00-05 vs day 06-23) compared to baseline. Ground any claim about "
            "timing risk in these fetched numbers rather than intuition."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "transaction_hour": {
                    "type": "integer",
                    "description": "Hour of day (0-23) the transaction occurred.",
                },
            },
            "required": ["transaction_hour"],
        },
    },
    {
        "name": "find_similar_orders",
        "description": (
            "Retrieves historical training orders similar to this one (same amount "
            "band, same account-tenure band, same time-of-day window) and reports how "
            "those precedents were actually labelled. Use this AFTER forming a "
            "preliminary hypothesis from the three calibration tools, to verify or "
            "revise that hypothesis against real precedent. If very few precedents are "
            "found, treat the evidence as weak."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "transaction_amount": {
                    "type": "number",
                    "description": "The order's transaction amount in USD.",
                },
                "account_age_days": {
                    "type": "integer",
                    "description": "Age of the account in days.",
                },
                "transaction_hour": {
                    "type": "integer",
                    "description": "Hour of day (0-23) the transaction occurred.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max number of precedent orders to retrieve (default 10, max 25).",
                },
            },
            "required": ["transaction_amount", "account_age_days", "transaction_hour"],
        },
    },
]

_JSON_TO_GEMINI_TYPE = {
    "object": types.Type.OBJECT,
    "number": types.Type.NUMBER,
    "integer": types.Type.INTEGER,
    "string": types.Type.STRING,
}


def _json_schema_to_gemini_schema(schema: dict) -> types.Schema:
    kwargs = {"type": _JSON_TO_GEMINI_TYPE[schema["type"]]}
    if "properties" in schema:
        kwargs["properties"] = {
            name: _json_schema_to_gemini_schema(sub) for name, sub in schema["properties"].items()
        }
    if "required" in schema:
        kwargs["required"] = schema["required"]
    if "description" in schema:
        kwargs["description"] = schema["description"]
    return types.Schema(**kwargs)


# Gemini tool declarations (typed objects, google-genai SDK).
TOOL_DECLARATIONS = types.Tool(function_declarations=[
    types.FunctionDeclaration(
        name=t["name"],
        description=t["description"],
        parameters=_json_schema_to_gemini_schema(t["parameters"]),
    )
    for t in _TOOL_SCHEMAS
])

# OpenAI-compatible tool declarations (plain dicts, used by the DeepInfra
# backend) -- OpenAI's function-calling format takes raw JSON Schema
# directly, so no conversion is needed beyond the {"type": "function", ...}
# wrapper every OpenAI-compatible endpoint expects.
OPENAI_TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": t["name"],
            "description": t["description"],
            "parameters": t["parameters"],
        },
    }
    for t in _TOOL_SCHEMAS
]
