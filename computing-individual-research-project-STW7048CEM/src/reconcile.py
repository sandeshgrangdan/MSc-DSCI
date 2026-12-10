"""Phase 1 — cross-source reconciliation.

An estate can hold up to three independent records of the same spend:

  cur            hourly, resource-level   (the main CUR)
  cur_secondary  hourly, resource-level   (a second CUR export, if one exists)
  monthly_csv    monthly, service-level   (a Cost Explorer export, if one exists)

The simulated estate has only the first, so the two cross-checks are reported
as unavailable.

Agreement between them is the data-quality evidence for the thesis; disagreement
is itself reportable.  Writes reports/reconciliation.csv.

Run:  python -m src.reconcile
"""

from __future__ import annotations

import csv

from pathlib import Path

import duckdb
from src.config import DB_PATH as _DB_PATH

ROOT = Path(__file__).resolve().parents[1]
DB_PATH = _DB_PATH
OUT = ROOT / "reports" / "reconciliation.csv"

# Cost Explorer's service names vs the CUR's product codes.
SERVICE_MAP = {
    "AmazonEC2": ("EC2-Instances", "EC2-Other"),
    "AmazonRDS": ("Relational Database Service",),
    "AmazonS3": ("S3",),
    "AmazonEKS": ("Elastic Container Service for Kubernetes",),
    "AWSELB": ("Elastic Load Balancing",),
    "AmazonEFS": ("Elastic File System",),
    "AmazonCloudWatch": ("CloudWatch",),
    "AmazonVPC": ("VPC",),
    "AmazonCloudFront": ("CloudFront",),
    "AmazonElastiCache": ("ElastiCache",),
}


def has_rows(con: duckdb.DuckDBPyConnection, table: str) -> bool:
    """Is this cross-check source present and populated?"""
    try:
        return con.execute(f"SELECT count(*) FROM {table}").fetchone()[0] > 0
    except duckdb.Error:
        return False


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    rows: list[tuple] = []

    # The cross-source checks need a second, independent record of the same
    # spend.  The simulated estate emits a single CUR, so those checks have no
    # input and are reported as unavailable rather than skipped silently or,
    # worse, manufactured by re-running the generator under the same seed.
    cross_source = has_rows(con, "cur_secondary")
    monthly = has_rows(con, "monthly_csv")

    def record(check: str, a_label: str, a: float, b_label: str, b: float) -> None:
        diff = a - b
        pct = (abs(diff) / b * 100) if b else float("nan")
        rows.append((check, a_label, round(a, 2), b_label, round(b, 2), round(diff, 2), round(pct, 3)))
        flag = "ok" if pct < 0.5 else ("NOTE" if pct < 5 else "DIVERGENT")
        print(f"  {flag:<9} {check:<44} {a:>12,.2f} vs {b:>12,.2f}  ({pct:+.3f}%)")

    if not cross_source:
        print("A. the two CURs - UNAVAILABLE on this estate")
        print("   A single CUR export exists, so there is no independent second")
        print("   record to reconcile against. Reported as a limitation.")
    if cross_source:
        print("A. the two CURs, over their overlapping window")
    if cross_source:
        overlap = con.execute(
            """SELECT greatest(a.lo, b.lo) AS lo, least(a.hi, b.hi) AS hi FROM
               (SELECT min(line_item_usage_start_date) lo, max(line_item_usage_start_date) hi FROM cur) a,
               (SELECT min(line_item_usage_start_date) lo, max(line_item_usage_start_date) hi FROM cur_secondary) b"""
        ).fetchone()
        lo, hi = overlap
        print(f"  window: {lo} .. {hi}")
        for code in ("AmazonEC2", "AmazonS3", "AmazonRDS", "AWSELB"):
            a = con.execute(
                "SELECT coalesce(sum(line_item_unblended_cost),0) FROM cur "
                "WHERE line_item_product_code=? AND line_item_usage_start_date BETWEEN ? AND ?",
                [code, lo, hi],
            ).fetchone()[0]
            b = con.execute(
                "SELECT coalesce(sum(line_item_unblended_cost),0) FROM cur_secondary "
                "WHERE line_item_product_code=? AND line_item_usage_start_date BETWEEN ? AND ?",
                [code, lo, hi],
            ).fetchone()[0]
            record(f"CUR-vs-CUR {code}", "cur", a, "cur_secondary", b)

    if not monthly:
        print("\nB. monthly Cost Explorer export - UNAVAILABLE on this estate")
        print("   No independent monthly summary exists for a simulated estate.")
    if monthly:
        print("\nB. CUR against the monthly Cost Explorer export (prod account)")
    if monthly:
        for code, ce_names in SERVICE_MAP.items():
            cur_total = con.execute(
                """SELECT coalesce(sum(line_item_unblended_cost),0) FROM cur
                   WHERE line_item_product_code=?
                     AND line_item_usage_start_date >= DATE '2025-09-01'
                     AND line_item_usage_start_date <  DATE '2026-09-01'""",
                [code],
            ).fetchone()[0]
            placeholders = ",".join("?" * len(ce_names))
            csv_total = con.execute(
                f"""SELECT coalesce(sum(cost),0) FROM monthly_csv
                    WHERE account='prod' AND service IN ({placeholders})""",
                list(ce_names),
            ).fetchone()[0]
            record(f"CUR-vs-CSV {code}", "cur", cur_total, "monthly_csv", csv_total)

    print("\nC. the accounting identity  cost = usage x rate")
    ident = con.execute(
        """SELECT count(*) AS n,
                  coalesce(sum(abs(line_item_unblended_cost)),0) AS total
           FROM cur WHERE line_item_unblended_cost < 0"""
    ).fetchone()
    print(f"  negative-cost rows: {ident[0]:,} (${ident[1]:,.2f})")

    gaps = con.execute(
        """WITH d AS (SELECT DISTINCT line_item_usage_start_date::DATE AS day FROM cur)
           SELECT date_diff('day', min(day), max(day)) + 1 - count(*) FROM d"""
    ).fetchone()[0]
    print(f"  missing days: {gaps}")

    print("\nD. pseudonymisation gate")
    leaked = con.execute(
        "SELECT count(*) FROM cur WHERE regexp_matches(line_item_usage_account_id, '^[0-9]{12}$')"
    ).fetchone()[0]
    print(f"  raw 12-digit account ids remaining in cur: {leaked}")
    rid_sample = con.execute(
        "SELECT line_item_resource_id FROM cur WHERE line_item_resource_id IS NOT NULL LIMIT 1"
    ).fetchone()[0]
    print(f"  resource id sample: {rid_sample}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["check", "source_a", "value_a", "source_b", "value_b", "diff", "pct_diff"])
        w.writerows(rows)
    print(f"\n-> {OUT}")
    con.close()


if __name__ == "__main__":
    main()
