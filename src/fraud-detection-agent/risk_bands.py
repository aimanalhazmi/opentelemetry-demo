"""
Shared band-edge definitions for the fraud-signal calibration tools.

Band edges are RETRIEVAL BUCKETS used to compute empirical fraud rates from
reference.db — they are NOT decision thresholds. Nothing here gates a
verdict directly; the agent reasons over the rates these buckets produce.

Defined once here so build_reference_db.py's summary and tools.py's live
queries can never drift apart.
"""

AMOUNT_BAND_EDGES = [50, 100, 200, 500, 1000]
TENURE_BAND_EDGES = [7, 30, 90, 180]
NIGHT_HOURS = frozenset(range(0, 6))  # 0-5 inclusive; 6-23 is "day"


def _band(value, edges: list, unit: str = "") -> str:
    if value < edges[0]:
        return f"<{edges[0]}{unit}"
    for lo, hi in zip(edges, edges[1:]):
        if lo <= value < hi:
            return f"{lo}-{hi - 1}{unit}"
    return f"{edges[-1]}{unit}+"


def _band_bounds(band: str, edges: list, unit: str = ""):
    """Return (lo, hi_exclusive) SQL bounds for a band label; either may be None (open-ended)."""
    if band == f"<{edges[0]}{unit}":
        return (None, edges[0])
    if band == f"{edges[-1]}{unit}+":
        return (edges[-1], None)
    for lo, hi in zip(edges, edges[1:]):
        if band == f"{lo}-{hi - 1}{unit}":
            return (lo, hi)
    raise ValueError(f"Unknown band label: {band!r}")


def _all_bands(edges: list, unit: str = "") -> list:
    bands = [f"<{edges[0]}{unit}"]
    bands += [f"{lo}-{hi - 1}{unit}" for lo, hi in zip(edges, edges[1:])]
    bands += [f"{edges[-1]}{unit}+"]
    return bands


def amount_band(amount: float) -> str:
    return _band(amount, AMOUNT_BAND_EDGES)


def amount_band_bounds(band: str):
    return _band_bounds(band, AMOUNT_BAND_EDGES)


def all_amount_bands() -> list:
    return _all_bands(AMOUNT_BAND_EDGES)


def tenure_band(age_days: int) -> str:
    return _band(age_days, TENURE_BAND_EDGES, unit="d")


def tenure_band_bounds(band: str):
    return _band_bounds(band, TENURE_BAND_EDGES, unit="d")


def all_tenure_bands() -> list:
    return _all_bands(TENURE_BAND_EDGES, unit="d")


def hour_window(hour: int) -> str:
    return "night(00-05)" if hour in NIGHT_HOURS else "day(06-23)"


def hour_window_bounds(window: str):
    """Return an inclusive (lo, hi) hour range for a window label."""
    if window == "night(00-05)":
        return (0, 5)
    if window == "day(06-23)":
        return (6, 23)
    raise ValueError(f"Unknown temporal window: {window!r}")
