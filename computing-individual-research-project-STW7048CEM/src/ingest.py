"""Phase 1 — ingest the CUR Parquet files into DuckDB, pseudonymised.

Builds the analysis database for the selected estate (see ``src/config.py``) with:

  cur_raw        external view over the Parquet files (nothing copied)
  cur            materialised, pseudonymised, typed analysis table
  account_map    raw account id -> A1..An alias  (PRIVATE, excluded from exports)
  monthly_csv    the eight per-account monthly exports, for reconciliation

Run:  python -m src.ingest
"""

from __future__ import annotations

import csv
import glob
import os
from pathlib import Path

import duckdb

from src.pseudonymise import pseudonymise

ROOT = Path(__file__).resolve().parents[1]
from src.config import DB_PATH, SOURCE, SOURCE_DIR

DATA_GLOB = SOURCE_DIR
if SOURCE == "synthetic":
    PRIMARY_REPORT = "synthetic_cur"
    SECONDARY_REPORT = ""          # the simulation emits a single report
else:
    PRIMARY_REPORT = "opencost_cur_report_definition"
    SECONDARY_REPORT = "CostVisualization"

# Columns kept from the 186 available. The rest are product_* attributes that are
# either constant, empty, or reconstructible; they stay reachable via cur_raw.
KEEP = [
    "identity_line_item_id",
    "bill_billing_period_start_date",
    "line_item_usage_account_id",
    "line_item_line_item_type",
    "line_item_usage_start_date",
    "line_item_usage_end_date",
    "line_item_product_code",
    "line_item_usage_type",
    "line_item_operation",
    "line_item_resource_id",
    "line_item_usage_amount",
    "line_item_unblended_cost",
    "line_item_blended_cost",
    "line_item_currency_code",
    "product_instance_type",
    "product_region",
    "product_product_family",
    "product_servicecode",
    "product_usagetype",
    "product_current_generation",
    "product_family",
    "pricing_term",
    "pricing_unit",
    "pricing_public_on_demand_cost",
    "reservation_effective_cost",
    "savings_plan_savings_plan_effective_cost",
]


def parquet_files(report: str) -> list[str]:
    """Deduplicated, realpath'd data files for one CUR report."""
    if not report:
        return []
    found = set()
    for ext in ("*.snappy.parquet", "*.parquet"):
        found |= {
            os.path.realpath(p)
            for p in glob.glob(str(DATA_GLOB / "**" / ext), recursive=True)
        }
    if SOURCE == "synthetic":
        return sorted(found)
    return sorted(p for p in found if f"/{report}/" in p)


def _column_expr(con: duckdb.DuckDBPyConnection, files: list[str]) -> str:
    """Select only KEEP columns that actually exist, NULL-filling the rest."""
    available = {
        r[0]
        for r in con.execute(
            f"DESCRIBE SELECT * FROM read_parquet({files!r}, union_by_name=true)"
        ).fetchall()
    }
    parts = []
    for col in KEEP:
        parts.append(col if col in available else f"CAST(NULL AS VARCHAR) AS {col}")
    missing = [c for c in KEEP if c not in available]
    if missing:
        print(f"  note: {len(missing)} expected columns absent: {', '.join(missing)}")
    return ", ".join(parts)


def build(con: duckdb.DuckDBPyConnection, report: str, table: str) -> int:
    files = parquet_files(report)
    if not files:
        print(f"  {report}: no files found — skipped")
        return 0
    print(f"  {report}: {len(files)} files")
    cols = _column_expr(con, files)
    con.execute(f"CREATE OR REPLACE VIEW {table}_raw AS SELECT * FROM read_parquet({files!r}, union_by_name=true)")
    con.execute(f"CREATE OR REPLACE TABLE {table}_stage AS SELECT {cols} FROM read_parquet({files!r}, union_by_name=true)")
    return con.execute(f"SELECT count(*) FROM {table}_stage").fetchone()[0]


def _ensure_hash_udf(con: duckdb.DuckDBPyConnection) -> None:
    """Register hash_rid once per connection; DuckDB rejects re-registration."""
    try:
        con.create_function(
            "hash_rid", lambda s: pseudonymise(s, prefix="r_"), ["VARCHAR"], "VARCHAR"
        )
    except duckdb.NotImplementedException:
        pass  # already registered on this connection


def pseudonymise_table(con: duckdb.DuckDBPyConnection, table: str) -> dict[str, str]:
    """Replace account ids with A-aliases and hash resource ids, in place.

    The alias map is built once, from the union of accounts seen across every
    ingested table, so the same raw account always gets the same alias.
    """
    accounts = [
        r[0]
        for r in con.execute(
            f"""SELECT line_item_usage_account_id FROM {table}_stage
                WHERE line_item_usage_account_id IS NOT NULL
                GROUP BY 1 ORDER BY sum(line_item_unblended_cost) DESC"""
        ).fetchall()
    ]
    con.execute("CREATE TABLE IF NOT EXISTS account_map (raw VARCHAR, alias VARCHAR)")
    known = dict(con.execute("SELECT raw, alias FROM account_map").fetchall())
    for acct in accounts:
        if acct not in known:
            known[acct] = f"A{len(known) + 1}"
            con.execute("INSERT INTO account_map VALUES (?, ?)", [acct, known[acct]])
    alias = {a: known[a] for a in accounts}

    _ensure_hash_udf(con)
    con.execute(
        f"""CREATE OR REPLACE TABLE {table} AS
            SELECT * REPLACE (
                m.alias                       AS line_item_usage_account_id,
                hash_rid(line_item_resource_id) AS line_item_resource_id
            )
            FROM {table}_stage s
            LEFT JOIN account_map m ON m.raw = s.line_item_usage_account_id"""
    )
    con.execute(f"ALTER TABLE {table} DROP COLUMN IF EXISTS raw")
    con.execute(f"ALTER TABLE {table} DROP COLUMN IF EXISTS alias")
    con.execute(f"DROP TABLE {table}_stage")
    return alias


def load_monthly_csv(con: duckdb.DuckDBPyConnection) -> int:
    """The eight per-account monthly exports, long-format, for reconciliation.

    These belong to the real estate, for which permission was withdrawn, so they
    are loaded only when that estate is explicitly selected.  Under the synthetic
    estate the table is created empty: a synthetic run must not carry withdrawn
    data, even as a reconciliation side-table.
    """
    rows: list[tuple] = []
    if SOURCE != "real":
        con.execute(
            "CREATE OR REPLACE TABLE monthly_csv "
            "(account VARCHAR, period DATE, service VARCHAR, cost DOUBLE)"
        )
        return 0
    for path in sorted((ROOT / "aws-cost").glob("*-costs.csv")):
        account = path.stem.replace("-costs", "")
        with path.open(encoding="utf-8-sig") as fh:
            reader = list(csv.reader(fh))
        header = [h.replace("($)", "") for h in reader[0]]
        for row in reader[1:]:
            period = row[0]
            if period == "Service total":
                continue
            for idx in range(1, len(header)):
                service = header[idx]
                if service == "Total costs":
                    continue
                raw = row[idx] if idx < len(row) else ""
                if raw not in ("", "0"):
                    rows.append((account, period, service, float(raw)))
    con.execute(
        "CREATE OR REPLACE TABLE monthly_csv "
        "(account VARCHAR, period DATE, service VARCHAR, cost DOUBLE)"
    )
    con.executemany("INSERT INTO monthly_csv VALUES (?, ?, ?, ?)", rows)
    return len(rows)


def main() -> None:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH))

    print("ingesting CUR parquet")
    n_primary = build(con, PRIMARY_REPORT, "cur")
    n_secondary = build(con, SECONDARY_REPORT, "cur_secondary")

    print("pseudonymising")
    alias = pseudonymise_table(con, "cur")
    if n_secondary:
        pseudonymise_table(con, "cur_secondary")
    print(f"  {len(alias)} account(s) aliased: {', '.join(sorted(alias.values()))}")

    print("loading monthly CSVs")
    n_monthly = load_monthly_csv(con)

    print()
    print(f"cur            {n_primary:>12,} rows")
    print(f"cur_secondary  {n_secondary:>12,} rows")
    print(f"monthly_csv    {n_monthly:>12,} rows")
    print(f"-> {DB_PATH}")
    con.close()


if __name__ == "__main__":
    main()
