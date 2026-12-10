"""Phase 4 - series construction.

Turns ``resource_hours`` into the univariate series the forecast ladder runs on.

Three decisions are made here and nowhere else, so they are documented once:

1. *Time zone*.  ``resource_hours.hour`` is a ``TIMESTAMPTZ`` truncated in the
   estate's local zone (UTC+05:45).  Reading it back in UTC puts every bucket at
   :15 past the hour and splits calendar days across the boundary, so the whole
   module pins ``Asia/Kathmandu``.  This reproduces the 508-day coverage quoted
   in the phase-0 facts.

2. *Incomplete days are dropped*.  The first and last calendar days hold 19 and
   8 billed hours respectively.  Keeping them would hand every model a fake
   level shift at both ends of the window, which flatters the drift model and
   punishes the naive one.  Only days with a full 24 distinct billed hours
   survive, leaving 2025-05-02 .. 2026-09-19 = 506 days.

3. *Scope*.  ``resource_hours`` covers the $93,927 of cost that carries a
   resource id, not the $2,593,768 estate total; account-level lines (tax, support)
   have no resource and are out of scope for a resource-driven forecast.

Run:  python -m src.forecast.dataset
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
from src.config import DB_PATH as _DB_PATH

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = _DB_PATH

LOCAL_TZ = "Asia/Kathmandu"

# The eight services that bill on every one of the 506 complete days and so can
# carry a per-service forecast without a synthetic zero regime.  Together they
# are $84.5k of the $93.9k resource-attributed cost.
TOP_SERVICES = (
    "AmazonEC2",
    "AmazonS3",
    "AmazonRDS",
    "AmazonEFS",
    "AmazonEKS",
    "AWSELB",
    "AmazonVPC",
    "AmazonCloudFront",
)

# Complete calendar days only.  Expressed once, reused by both queries.
_FULL_DAYS = """
WITH full_days AS (
    SELECT CAST(hour AS DATE) AS d
    FROM resource_hours
    GROUP BY 1
    HAVING count(DISTINCT hour) = 24
)
"""

_DAILY_SQL = _FULL_DAYS + """
SELECT CAST(h.hour AS DATE) AS d,
       h.service           AS service,
       sum(h.cost)         AS cost
FROM resource_hours h
JOIN full_days f ON CAST(h.hour AS DATE) = f.d
GROUP BY 1, 2
ORDER BY 1, 2
"""

_HOURLY_SQL = _FULL_DAYS + """
SELECT h.hour       AS hour,
       sum(h.cost)  AS cost
FROM resource_hours h
JOIN full_days f ON CAST(h.hour AS DATE) = f.d
GROUP BY 1
ORDER BY 1
"""


def _connect() -> duckdb.DuckDBPyConnection:
    """Open the warehouse read-only.  Another phase holds the write lock."""
    con = duckdb.connect(str(DB_PATH), read_only=True)
    con.execute(f"SET TimeZone='{LOCAL_TZ}'")
    return con


def load_daily() -> pd.DataFrame:
    """Daily cost, one column per series.

    Returns a frame indexed by ``date`` with a ``TOTAL`` column and one column
    per member of :data:`TOP_SERVICES`.  The index is a gapless daily range, so
    a lag of k is always exactly k days.
    """
    con = _connect()
    try:
        long = con.execute(_DAILY_SQL).fetchdf()
    finally:
        con.close()

    wide = long.pivot_table(index="d", columns="service", values="cost", aggfunc="sum")
    wide.index = pd.DatetimeIndex(pd.to_datetime(wide.index), name="date")
    wide = wide.sort_index()

    full = pd.date_range(wide.index.min(), wide.index.max(), freq="D", name="date")
    if len(full) != len(wide):
        raise ValueError(f"daily index has gaps: {len(wide)} rows over {len(full)} days")

    out = pd.DataFrame(index=wide.index)
    out["TOTAL"] = wide.sum(axis=1)
    for svc in TOP_SERVICES:
        if svc not in wide.columns:
            raise KeyError(f"service {svc} absent from resource_hours")
        out[svc] = wide[svc].fillna(0.0)
    return out.astype(float)


def load_hourly() -> pd.Series:
    """Total cost per hour over the same complete days.

    The hourly series is what tests H4: a 24-hour seasonal period is only
    visible before daily aggregation destroys it.
    """
    con = _connect()
    try:
        raw = con.execute(_HOURLY_SQL).fetchdf()
    finally:
        con.close()

    s = pd.Series(raw["cost"].to_numpy(dtype=float), name="TOTAL_HOURLY")
    idx = pd.DatetimeIndex(pd.to_datetime(raw["hour"], utc=True)).tz_convert(LOCAL_TZ)
    s.index = idx.tz_localize(None).rename("hour")
    s = s.sort_index()

    full = pd.date_range(s.index.min(), s.index.max(), freq="h")
    if len(full) != len(s):
        raise ValueError(f"hourly index has gaps: {len(s)} rows over {len(full)} hours")
    return s


def series_catalogue() -> dict[str, dict]:
    """Every (level, series) the harness backtests.

    Each entry carries the series itself, the seasonal period used for the MASE
    denominator, and the horizons in native steps.  Daily horizons are 1, 7 and
    30 days; the hourly level uses the same horizons expressed as 24, 168 and
    720 hours so the two levels stay comparable.
    """
    daily = load_daily()
    cat: dict[str, dict] = {}
    for col in daily.columns:
        level = "daily_total" if col == "TOTAL" else f"daily_service:{col}"
        cat[level] = {
            "y": daily[col],
            "freq": "D",
            "season": 7,
            "horizons": (1, 7, 30),
            "horizon_days": {1: 1, 7: 7, 30: 30},
        }
    hourly = load_hourly()
    cat["hourly_total"] = {
        "y": hourly,
        "freq": "h",
        "season": 24,
        "horizons": (24, 168, 720),
        "horizon_days": {24: 1, 168: 7, 720: 30},
    }
    return cat


def main() -> None:
    daily = load_daily()
    hourly = load_hourly()

    print(f"daily   {len(daily)} days  {daily.index.min().date()} .. {daily.index.max().date()}")
    print(f"hourly  {len(hourly)} hours ({len(hourly) / 24:.0f} days)")
    print(f"total cost in scope  ${daily['TOTAL'].sum():,.0f}")
    print("\nper-series totals and level shift (first 90 days vs last 90 days)")
    rows = []
    for col in daily.columns:
        s = daily[col]
        rows.append(
            {
                "series": col,
                "cost": round(s.sum(), 0),
                "mean_per_day": round(s.mean(), 2),
                "first90": round(s.iloc[:90].mean(), 2),
                "last90": round(s.iloc[-90:].mean(), 2),
                "change_pct": round(100 * (s.iloc[-90:].mean() / s.iloc[:90].mean() - 1), 1),
            }
        )
    print(pd.DataFrame(rows).to_string(index=False))

    print("\nday-of-week profile of the daily total (ratio to overall mean)")
    dow = daily["TOTAL"].groupby(daily.index.dayofweek).mean() / daily["TOTAL"].mean()
    print(dow.round(3).to_string())

    print("\nhour-of-day profile of the hourly total (ratio to overall mean)")
    hod = hourly.groupby(hourly.index.hour).mean() / hourly.mean()
    print(f"  peak/trough {hod.max() / hod.min():.3f}   sd {hod.std():.4f}")


if __name__ == "__main__":
    main()
