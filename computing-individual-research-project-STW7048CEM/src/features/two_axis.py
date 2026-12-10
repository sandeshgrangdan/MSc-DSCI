"""Phase 2 — the two-axis decomposition.

The thesis's central claim is that a cloud bill is a two-axis sensor: for many
services it records both what was *allocated* (paid for by existing) and what was
*demanded* (paid for by doing work), for the same resource in the same hour.

Classification is driven primarily by ``pricing_unit``, which is a stronger and
more general signal than the usage-type string:

  ALLOCATION  time- or capacity-denominated: Hrs, GB-Mo, Keys, Secrets,
              Alarms, provisioned capacity units.  Billed whether used or not.
  DEMAND      work-denominated: GB transferred, Requests, Events, IOs, LCU-Hrs,
              conversion minutes, DPU-Hours.  Billed in proportion to work.
  MARKER      AWS's own waste labels, e.g. PublicIPv4:IdleAddress.
  OTHER       tax, support, fees — excluded from ratios.

A resource whose allocation cost greatly exceeds its demand cost is paying to
exist rather than to work.  That ratio is the proxy for the CPU utilisation this
estate never collected.

Run:  python -m src.features.two_axis
"""

from __future__ import annotations

from pathlib import Path

import duckdb
from src.config import DB_PATH as _DB_PATH

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = _DB_PATH
OUT = ROOT / "reports" / "two_axis_taxonomy.csv"

ALLOCATION_UNITS = (
    "Hrs", "Hours", "Hour", "GB-Mo", "GB-month", "Keys", "Secrets", "Metrics",
    "Alarms", "Month", "WriteCapacityUnit-Hrs", "ReadCapacityUnit-Hrs",
    "GiBps-mo", "HostedZone",
)
DEMAND_UNITS = (
    "GB", "Requests", "Request", "Events", "IOs", "API Request", "API Requests",
    "Messages", "LCU-Hrs", "minutes", "DPU-Hour", "vCPU-Hours",
    "Lambda-GB-Second", "WriteRequestUnits", "ReadRequestUnits",
)

# Usage-type patterns that override the unit-based rule.
# LCU-Hrs is time-denominated but measures consumed capacity, so it is demand.
# Idle-address lines are AWS telling us directly that something is wasted.
OVERRIDES = (
    ("%IdleAddress%", "marker_idle"),
    ("%LCUUsage%", "demand"),
    ("%CPUCredits%", "demand"),
    ("%DataTransfer%", "demand"),
    ("%DataAccess%", "demand"),
    ("%-Bytes", "demand"),
)

CLASSIFY_SQL = f"""
CREATE OR REPLACE TABLE usage_type_axis AS
SELECT
    line_item_usage_type                       AS usage_type,
    any_value(line_item_product_code)          AS service,
    any_value(pricing_unit)                    AS unit,
    CASE
        {" ".join(f"WHEN line_item_usage_type LIKE '{p}' THEN '{a}'" for p, a in OVERRIDES)}
        WHEN pricing_unit IN {ALLOCATION_UNITS!r} THEN 'allocation'
        WHEN pricing_unit IN {DEMAND_UNITS!r}     THEN 'demand'
        ELSE 'other'
    END                                        AS axis,
    count(*)                                   AS n_rows,
    sum(line_item_unblended_cost)              AS cost
FROM cur
GROUP BY line_item_usage_type,
         CASE
            {" ".join(f"WHEN line_item_usage_type LIKE '{p}' THEN '{a}'" for p, a in OVERRIDES)}
            WHEN pricing_unit IN {ALLOCATION_UNITS!r} THEN 'allocation'
            WHEN pricing_unit IN {DEMAND_UNITS!r}     THEN 'demand'
            ELSE 'other'
         END
"""

RESOURCE_HOURS_SQL = """
CREATE OR REPLACE TABLE resource_hours AS
SELECT
    c.line_item_resource_id                                   AS resource_id,
    c.line_item_product_code                                  AS service,
    date_trunc('hour', c.line_item_usage_start_date)          AS hour,
    any_value(c.product_instance_type)                        AS instance_type,
    any_value(c.product_region)                               AS region,
    sum(c.line_item_unblended_cost)                           AS cost,
    sum(CASE WHEN a.axis='allocation'  THEN c.line_item_unblended_cost ELSE 0 END) AS alloc_cost,
    sum(CASE WHEN a.axis='demand'      THEN c.line_item_unblended_cost ELSE 0 END) AS demand_cost,
    sum(CASE WHEN a.axis='marker_idle' THEN c.line_item_unblended_cost ELSE 0 END) AS idle_cost,
    -- Everything not on an axis: taxes, fees, and any usage type the taxonomy
    -- does not yet classify.  Carrying it explicitly keeps the identity
    --     cost = alloc_cost + demand_cost + idle_cost + other_cost
    -- exactly true, which is what the reconciliation test asserts.
    sum(CASE WHEN a.axis IS NULL OR a.axis='other'
             THEN c.line_item_unblended_cost ELSE 0 END)                           AS other_cost,
    sum(CASE WHEN a.axis='allocation'  THEN c.line_item_usage_amount   ELSE 0 END) AS alloc_qty,
    sum(CASE WHEN a.axis='demand'      THEN c.line_item_usage_amount   ELSE 0 END) AS demand_qty
FROM cur c
LEFT JOIN usage_type_axis a ON a.usage_type = c.line_item_usage_type
WHERE c.line_item_resource_id IS NOT NULL AND c.line_item_resource_id <> ''
GROUP BY 1, 2, 3
"""

RESOURCE_SQL = """
CREATE OR REPLACE TABLE resource_profile AS
WITH span AS (
    SELECT
        resource_id,
        any_value(service)                          AS service,
        any_value(instance_type)                    AS instance_type,
        any_value(region)                           AS region,
        min(hour)                                   AS first_hour,
        max(hour)                                   AS last_hour,
        count(DISTINCT hour)                        AS billed_hours,
        date_diff('hour', min(hour), max(hour)) + 1 AS wall_hours,
        sum(cost)                                   AS cost,
        sum(alloc_cost)                             AS alloc_cost,
        sum(demand_cost)                            AS demand_cost,
        sum(idle_cost)                              AS idle_cost,
        sum(other_cost)                             AS other_cost,
        avg(cost)                                   AS mean_hourly_cost,
        stddev_pop(cost)                            AS sd_hourly_cost,
        max(cost)                                   AS max_hourly_cost,
        min(cost)                                   AS min_hourly_cost
    FROM resource_hours
    GROUP BY resource_id
)
SELECT
    *,
    -- duty cycle: hours actually billed vs hours between birth and death.
    -- 1.0 means it ran every hour of its life; low means intermittent.
    billed_hours::DOUBLE / nullif(wall_hours, 0)        AS duty_cycle,
    -- coefficient of variation of hourly cost. 0 = perfectly constant.
    sd_hourly_cost / nullif(mean_hourly_cost, 0)        AS cost_cv,
    -- flatness bounded to (0, 1]: 1.0 means identical cost every hour, i.e. no
    -- scaling response to load, i.e. provisioned for peak and left there.
    1.0 / (1.0 + (sd_hourly_cost / nullif(mean_hourly_cost, 0)))  AS flatness,
    -- demand_share is the primary utilisation proxy and is bounded [0, 1]:
    -- 0.0 means the resource is billed purely for existing.  NULL means the
    -- service emits no demand axis at all, which is itself informative.
    demand_cost / nullif(alloc_cost + demand_cost, 0)   AS demand_share,
    -- log ratio keeps the tail usable as a model feature; the raw ratio
    -- explodes when demand approaches zero.
    CASE WHEN demand_cost > 0 AND alloc_cost > 0
         THEN ln(alloc_cost / demand_cost) END          AS log_alloc_demand,
    (demand_cost = 0 AND alloc_cost > 0)                AS pure_allocation,
    CASE
        WHEN wall_hours <    1 THEN 'a_subhour'
        WHEN wall_hours <   24 THEN 'b_day'
        WHEN wall_hours <  168 THEN 'c_week'
        WHEN wall_hours <  720 THEN 'd_month'
        WHEN wall_hours < 4320 THEN 'e_halfyear'
        ELSE                        'f_persistent'
    END                                                 AS lifecycle_class
FROM span
"""


def main() -> None:
    con = duckdb.connect(str(DB_PATH))

    print("classifying usage types by axis")
    con.execute(CLASSIFY_SQL)
    summary = con.execute(
        """SELECT axis, count(*) AS n_types, round(sum(cost), 0) AS cost,
                  round(100 * sum(cost) / sum(sum(cost)) OVER (), 1) AS pct
           FROM usage_type_axis GROUP BY 1 ORDER BY cost DESC"""
    ).fetchdf()
    print(summary.to_string(index=False))

    unclassified = con.execute(
        "SELECT count(*), coalesce(round(sum(cost),0),0) FROM usage_type_axis "
        "WHERE axis='other' AND cost > 50"
    ).fetchone()
    print(f"\n  unclassified types over $50: {unclassified[0]} (${unclassified[1]:,.0f})")

    print("\nbuilding resource-hour table")
    con.execute(RESOURCE_HOURS_SQL)
    n_rh = con.execute("SELECT count(*) FROM resource_hours").fetchone()[0]
    print(f"  {n_rh:,} resource-hours")

    print("building resource profiles")
    con.execute(RESOURCE_SQL)
    n_rp = con.execute("SELECT count(*) FROM resource_profile").fetchone()[0]
    print(f"  {n_rp:,} resources")

    print("\nallocation vs demand, by service")
    print(
        con.execute(
            """SELECT service,
                      round(sum(alloc_cost), 0)  AS allocation,
                      round(sum(demand_cost), 0) AS demand,
                      round(sum(alloc_cost) / nullif(sum(demand_cost), 0), 1) AS ratio,
                      count(*) AS resources
               FROM resource_profile GROUP BY 1
               HAVING sum(alloc_cost) + sum(demand_cost) > 500
               ORDER BY allocation DESC LIMIT 12"""
        ).fetchdf().to_string(index=False)
    )

    con.execute(f"COPY usage_type_axis TO '{OUT}' (HEADER, DELIMITER ',')")
    print(f"\n-> {OUT}")
    con.close()


if __name__ == "__main__":
    main()
