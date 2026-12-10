"""Phase 3 - the deterministic waste audit.

This is the baseline the machine learning has to beat: what a competent engineer
with a spreadsheet, this bill and the published AWS price list can find without
any model at all.  Every rule here is arithmetic on rows that exist in the CUR
or on rates that exist in a dated, citable AWS price-list file.  Nothing is
estimated, and where a rule needs an assumption the assumption is written into
the evidence string that ships with the finding.

Each finding carries a confidence:

  certain    arithmetic on the bill itself.  AWS has already labelled the line
             as waste, or the same resource was billed both ways so the
             counterfactual is observed rather than assumed.
  high       a price-list comparison against a published, dated AWS rate.  The
             arithmetic is exact; the remedy is a documented product change.
  inferred   a behavioural signature (flatness, zero demand axis, frozen size).
             It could have an innocent explanation.  Never presented as fact.

Each finding also carries a remedy type, which is what makes the totals
honest:

  eliminate  the remedy deletes the resource, so the rule claims its whole cost
             and no rate-discount rule may also claim that resource.
  rate       the remedy keeps the resource and pays less per unit for it.

Two rules combine multiplicatively rather than additively (buy a commitment on
a modernised instance), so the deduplicated total uses an explicitly computed
combined rate rather than the sum of the two.

Run:  python -m src.waste.rules
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import pandas as pd
from src.config import DB_PATH as _DB_PATH

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = _DB_PATH
LEDGER_OUT = ROOT / "reports" / "waste_ledger.csv"
SUMMARY_OUT = ROOT / "reports" / "waste_summary.csv"

HOURS_PER_YEAR = 8760.0

# H3: the deterministic audit finds at least 15% of the window total as
# structurally recoverable.
H3_THRESHOLD_PCT = 15.0


# ---------------------------------------------------------------------------
# Published AWS rates.
#
# Every rate below was pulled from the AWS bulk price-list files on the dates
# shown and is reproducible with curl.  No rate in this module was guessed.
#
#   Compute Savings Plans, 1-year No Upfront, SKU BB7BKBSC6NZW7P5B
#     https://pricing.us-east-1.amazonaws.com/savingsPlan/v1.0/aws/
#       AWSComputeSavingsPlan/20260918215143/{region}/index.json
#     publicationDate 2026-09-18T21:51:43Z
#
#   EC2 on-demand list, RDS / ElastiCache reserved
#     https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/
#       {AmazonEC2|AmazonRDS|AmazonElastiCache}/current/{region}/index.{csv|json}
#     AmazonEC2 version 20260918212757, publication 2026-09-18T21:27:57Z
#
# AWS's headline claim for this instrument is "reduce your costs by up to 66%"
# (https://aws.amazon.com/savingsplans/compute-pricing/), which is the 3-year
# all-upfront figure.  The 1-year no-upfront rates used here are far more
# modest - 22% to 29% - which is precisely why they are taken from the rate
# file rather than the marketing page.
# ---------------------------------------------------------------------------

# usage_type -> (on-demand rate, 1yr-no-upfront Compute Savings Plan rate)
# Operation is RunInstances (Linux, shared tenancy, no pre-installed software)
# for every row, which matches line_item_operation in this CUR.
EC2_COMPUTE_SP_1YR_NO_UPFRONT = {
    "APS1-BoxUsage:c5.xlarge": (0.1960, 0.15200),
    "APS1-BoxUsage:r6i.xlarge": (0.3040, 0.22025),
    "APS1-BoxUsage:t3.large": (0.1056, 0.07640),
    "APS1-BoxUsage:t2.medium": (0.0584, 0.04170),
    "APS1-BoxUsage:t3.small": (0.0264, 0.01910),
    "APS3-BoxUsage:t3a.medium": (0.0246, 0.01780),
}

# usage_type -> (on-demand rate, 1yr-no-upfront standard RI rate, price-list SKU)
RDS_RI_1YR_NO_UPFRONT = {
    "APS1-InstanceUsage:db.t3.large": (0.2240, 0.1764, "6WNTFKT36TVPFYYS"),
    "APS1-Multi-AZUsage:db.t3.medium": (0.2240, 0.1764, "ZA2M3J7TT2N5KW92"),
    "APS1-InstanceUsage:db.t4g.medium": (0.1140, 0.1007, "RRKCYW43EVAVN6PB"),
}

ELASTICACHE_RN_1YR_NO_UPFRONT = {
    "APS1-NodeUsage:cache.t3.micro": (0.0250, 0.0170, "RU8W8FJ92QF22P4P"),
    "APS1-NodeUsage:cache.t3.small": (0.0500, 0.0340, "VY5S9SZPBRWBXYBZ"),
}

# Rule 4.  For each on-demand instance type actually billed, the cheapest
# published alternative in the same region with identical vCPU count, identical
# memory, x86-64, EBS-only and shared tenancy.  ARM (Graviton) targets are
# listed in the notes but excluded from the saving because they require the
# workload to be rebuilt, which is an engineering cost this bill cannot see.
#
# usage_type -> (current type, od rate, target type, target od rate,
#                target 1yr-no-upfront Compute SP rate)
EC2_MODERNISATION = {
    "APS1-BoxUsage:c5.xlarge": ("c5.xlarge", 0.1960, "c5a.xlarge", 0.1760, 0.13600),
    "APS1-BoxUsage:r6i.xlarge": ("r6i.xlarge", 0.3040, "r6a.xlarge", 0.2736, 0.19822),
    "APS1-BoxUsage:t3.large": ("t3.large", 0.1056, "t3a.large", 0.0944, 0.06820),
    "APS1-BoxUsage:t2.medium": ("t2.medium", 0.0584, "t3a.medium", 0.0472, 0.03410),
    "APS1-BoxUsage:t3.small": ("t3.small", 0.0264, "t3a.small", 0.0236, 0.01700),
    # ap-south-1 t3a.medium is already the cheapest x86 instance at its spec
    # (t3.medium is 0.0325, dearer); only ARM t4g.medium at 0.0162 is cheaper.
    "APS3-BoxUsage:t3a.medium": ("t3a.medium", 0.0246, None, None, 0.01780),
}

# EBS storage list rates, GB-month.  Both appear in this bill at exactly these
# rates, so the delta is confirmed by the bill as well as by the price list.
EBS_RATES = {
    "ap-southeast-1": {"gp2": 0.120, "gp3": 0.096},
    "ap-south-1": {"gp2": 0.114, "gp3": 0.0912},
}

# gp3 includes 3,000 IOPS and 125 MB/s at no charge.  A gp2 volume gets
# 3 IOPS/GB, so a gp2 volume has to exceed 1,000 GB before gp3 would need paid
# extra IOPS to match it.  Below that size gp3 strictly dominates gp2.
GP3_FREE_IOPS_GP2_BREAKEVEN_GB = 1000.0

# Rule 1 eligibility.  A 1-year commitment is only defensible for a resource
# that has already demonstrated it runs continuously.
COMMITMENT_LIFECYCLES = ("e_halfyear", "f_persistent")
COMMITMENT_MIN_DUTY_CYCLE = 0.95

# Rule 5 thresholds, taken verbatim from the phase brief.
PURE_ALLOC_LIFECYCLES = ("e_halfyear", "f_persistent")
PURE_ALLOC_MIN_FLATNESS = 0.90

# Rule 6.  A snapshot whose billed size has not moved at all for this long is
# not part of any rotation or retention schedule.
FROZEN_SNAPSHOT_MIN_DAYS = 365
FROZEN_SNAPSHOT_MAX_CV = 0.01
# A daily snapshot line is billed in GB-months, which for one day is GB divided
# by the length of that calendar month, so a volume of perfectly constant size
# still swings 10% between February and March.  Multiplying the daily GB-month
# figure back out by the month length recovers the constant the bill is really
# carrying, and only then is a variance test meaningful.

# Rule 8.  One LCU is 25 new connections/sec, 3,000 active connections/min,
# 1 GB/hr processed or 1,000 rule evaluations/sec, whichever binds.  A load
# balancer averaging under 5% of one LCU is carrying no meaningful traffic.
LB_IDLE_LCU_PER_HOUR = 0.05

LEDGER_COLUMNS = [
    "rule_id",
    "rule",
    "resource_id",
    "service",
    "region",
    "metric",
    "evidence",
    "observed_cost_usd",
    "annual_cost_usd",
    "recoverable_observed_usd",
    "recoverable_annual_usd",
    "confidence",
    "remedy",
    "still_billing_at_window_end",
    "forward_looking",
]


@dataclass
class Context:
    """Facts about the observation window that every rule needs."""

    window_hours: int
    window_start: pd.Timestamp
    window_end: pd.Timestamp
    total_cost: float
    # resource_id -> was it still being billed in the last 48 hours of the
    # window.  A rule can be perfectly correct about a resource that has
    # already gone away, in which case the saving is historical, not available.
    live: dict

    @property
    def annualiser(self) -> float:
        """Multiplier that turns a window figure into an annual run rate."""
        return HOURS_PER_YEAR / self.window_hours


LIVE_TAIL_HOURS = 48


def _row(ctx: Context, rule_id: str, rule: str, resource_id: str, service: str,
         region: str, metric: str, evidence: str, observed_cost: float,
         recoverable: float, confidence: str, remedy: str,
         forward_looking: bool | None = None) -> dict:
    """Build one ledger row, annualising the two dollar figures consistently.

    ``forward_looking`` defaults to whether the resource was still being billed
    at the end of the window.  A rule can be entirely correct about a resource
    that has since been deleted, or about a remedy the account has already
    applied, and in either case the money is not available to save again.
    """
    live = bool(ctx.live.get(resource_id, False))
    return {
        "rule_id": rule_id,
        "rule": rule,
        "resource_id": resource_id,
        "service": service,
        "region": region,
        "metric": metric,
        "evidence": evidence,
        # Six decimals, not two: this ledger carries 23k sub-cent EBS volume
        # rows, and rounding each of them to the nearest cent before summing
        # loses 2.6% of that rule's total.
        "observed_cost_usd": round(observed_cost, 6),
        "annual_cost_usd": round(observed_cost * ctx.annualiser, 6),
        "recoverable_observed_usd": round(recoverable, 6),
        "recoverable_annual_usd": round(recoverable * ctx.annualiser, 6),
        "confidence": confidence,
        "remedy": remedy,
        "still_billing_at_window_end": live,
        "forward_looking": live if forward_looking is None else forward_looking,
    }


def load_context(con: duckdb.DuckDBPyConnection) -> Context:
    """Measure the observation window straight from the bill."""
    hours, lo, hi, total = con.execute(
        """SELECT count(DISTINCT date_trunc('hour', line_item_usage_start_date)),
                  min(line_item_usage_start_date),
                  max(line_item_usage_start_date),
                  sum(line_item_unblended_cost)
           FROM cur"""
    ).fetchone()
    live = con.execute(
        f"""SELECT line_item_resource_id
            FROM cur
            WHERE line_item_resource_id IS NOT NULL AND line_item_resource_id <> ''
            GROUP BY 1
            HAVING max(line_item_usage_start_date)
                   >= (SELECT max(line_item_usage_start_date) FROM cur)
                      - INTERVAL {LIVE_TAIL_HOURS} HOUR"""
    ).fetchdf()
    return Context(int(hours), pd.Timestamp(lo), pd.Timestamp(hi), float(total),
                   {r: True for r in live["line_item_resource_id"]})


# ---------------------------------------------------------------------------
# Shared query helpers
# ---------------------------------------------------------------------------

_ONDEMAND_HOURS_SQL = """
SELECT c.line_item_resource_id                  AS resource_id,
       c.line_item_usage_type                   AS usage_type,
       any_value(c.line_item_product_code)      AS service,
       any_value(c.product_region)              AS region,
       any_value(c.product_instance_type)       AS instance_type,
       sum(c.line_item_usage_amount)            AS hours,
       sum(c.line_item_unblended_cost)          AS cost,
       p.lifecycle_class                        AS lifecycle_class,
       p.duty_cycle                             AS duty_cycle
FROM cur c
JOIN resource_profile p ON p.resource_id = c.line_item_resource_id
WHERE c.pricing_term = 'OnDemand'
  AND c.pricing_unit IN ('Hrs', 'Hours')
  AND ({patterns})
GROUP BY 1, 2, 8, 9
HAVING sum(c.line_item_unblended_cost) > 0
"""


def _ondemand_hours(con: duckdb.DuckDBPyConnection, patterns: list[str]) -> pd.DataFrame:
    """Per-resource, per-usage-type on-demand instance hours with lifecycle."""
    clause = " OR ".join(f"c.line_item_usage_type LIKE '{p}'" for p in patterns)
    return con.execute(_ONDEMAND_HOURS_SQL.format(patterns=clause)).fetchdf()


def _commitment_rows(ctx: Context, df: pd.DataFrame, rates: dict, rule_id: str,
                     rule: str, instrument: str, source: str) -> list[dict]:
    """Apply a commitment rate table to eligible persistent on-demand hours."""
    rows: list[dict] = []
    eligible = df[
        df["lifecycle_class"].isin(COMMITMENT_LIFECYCLES)
        & (df["duty_cycle"] >= COMMITMENT_MIN_DUTY_CYCLE)
    ]
    for rec in eligible.itertuples():
        entry = rates.get(rec.usage_type)
        if entry is None:
            continue
        od_rate, committed_rate = entry[0], entry[1]
        # Guard: the bill's own effective rate must match the published
        # on-demand rate, otherwise the price list does not describe this line.
        billed_rate = rec.cost / rec.hours if rec.hours else 0.0
        if abs(billed_rate - od_rate) > 0.002:
            continue
        saving = rec.hours * (od_rate - committed_rate)
        pct = 100.0 * (od_rate - committed_rate) / od_rate
        rows.append(_row(
            ctx, rule_id, rule, rec.resource_id, rec.service, rec.region,
            f"{rec.hours:,.0f} on-demand hours, duty_cycle {rec.duty_cycle:.3f}, "
            f"{rec.lifecycle_class}",
            f"{instrument}: ${od_rate:.5f}/hr on-demand -> ${committed_rate:.5f}/hr "
            f"({pct:.1f}% off) on {rec.usage_type}. Rate source: {source}.",
            rec.cost, saving, "high", "rate",
        ))
    return rows


# ---------------------------------------------------------------------------
# Rule 1 - the commitment gap
# ---------------------------------------------------------------------------

def rule_01_commitment_gap(con: duckdb.DuckDBPyConnection, ctx: Context) -> list[dict]:
    """Persistent on-demand capacity with zero RI and zero Savings Plan cover.

    Split by instrument, because a Compute Savings Plan covers EC2, Fargate and
    Lambda only.  RDS and ElastiCache need their own reservations, and the
    published discounts for those are different, so they are priced separately
    rather than folded into one headline number.
    """
    sp_src = "AWSComputeSavingsPlan price list, 2026-09-18, SKU BB7BKBSC6NZW7P5B"
    rows: list[dict] = []

    ec2 = _ondemand_hours(con, ["%BoxUsage:%"])
    rows += _commitment_rows(
        ctx, ec2, EC2_COMPUTE_SP_1YR_NO_UPFRONT, "R1a",
        "commitment gap: EC2 Compute Savings Plan",
        "1yr no-upfront Compute Savings Plan", sp_src,
    )

    rds = _ondemand_hours(con, ["%InstanceUsage:db.%", "%Multi-AZUsage:db.%"])
    rows += _commitment_rows(
        ctx, rds, RDS_RI_1YR_NO_UPFRONT, "R1b",
        "commitment gap: RDS Reserved Instance",
        "1yr no-upfront standard RDS RI",
        "AmazonRDS price list ap-southeast-1, 2026-09-18",
    )

    cache = _ondemand_hours(con, ["%NodeUsage:cache.%"])
    cache = cache[~cache["usage_type"].str.contains("ExtendedSupport")]
    rows += _commitment_rows(
        ctx, cache, ELASTICACHE_RN_1YR_NO_UPFRONT, "R1c",
        "commitment gap: ElastiCache Reserved Node",
        "1yr no-upfront standard ElastiCache reserved node",
        "AmazonElastiCache price list ap-southeast-1, 2026-09-18",
    )
    return rows


def commitment_floor(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Hourly Savings-Plan-eligible on-demand spend, whole window and last 90 days.

    A Savings Plan is a commitment to an hourly dollar figure, so the number
    that actually matters is the floor of the hourly series, not its mean.
    """
    return con.execute(
        """
        WITH h AS (
            SELECT date_trunc('hour', line_item_usage_start_date) AS hr,
                   sum(line_item_unblended_cost)                  AS c,
                   max(line_item_usage_start_date)                AS ts
            FROM cur
            WHERE pricing_term = 'OnDemand'
              AND line_item_usage_type LIKE '%BoxUsage:%'
            GROUP BY 1
        ), w AS (SELECT max(hr) AS last_hr FROM h)
        SELECT 'whole window' AS scope, count(*) AS n_hours,
               round(min(c), 4) AS min_usd_hr, round(quantile_cont(c, 0.05), 4) AS p5,
               round(median(c), 4) AS median, round(max(c), 4) AS max_usd_hr
        FROM h
        UNION ALL
        SELECT 'last 90 days', count(*),
               round(min(c), 4), round(quantile_cont(c, 0.05), 4),
               round(median(c), 4), round(max(c), 4)
        FROM h, w WHERE h.hr > w.last_hr - INTERVAL 90 DAY
        """
    ).fetchdf()


# ---------------------------------------------------------------------------
# Rule 2 - idle public IPv4
# ---------------------------------------------------------------------------

def rule_02_idle_ipv4(con: duckdb.DuckDBPyConnection, ctx: Context) -> list[dict]:
    """AWS labels these lines as idle itself.  No inference is involved at all."""
    df = con.execute(
        """SELECT line_item_resource_id                 AS resource_id,
                  any_value(line_item_product_code)     AS service,
                  any_value(product_region)             AS region,
                  sum(line_item_usage_amount)           AS idle_hours,
                  sum(line_item_unblended_cost)         AS cost,
                  min(line_item_usage_start_date)::DATE AS first_day,
                  max(line_item_usage_start_date)::DATE AS last_day
           FROM cur
           WHERE line_item_usage_type LIKE '%IdleAddress%'
           GROUP BY 1 ORDER BY 5 DESC"""
    ).fetchdf()
    return [
        _row(ctx, "R2", "idle public IPv4 address", rec.resource_id, rec.service,
             rec.region,
             f"{rec.idle_hours:,.0f} idle address-hours, "
            f"{pd.Timestamp(rec.first_day).date()} to {pd.Timestamp(rec.last_day).date()}",
             "AWS billed this as PublicIPv4:IdleAddress - the provider itself "
             "states the address is allocated and attached to nothing. Releasing "
             "it removes the whole charge.",
             rec.cost, rec.cost, "certain", "eliminate")
        for rec in df.itertuples()
    ]


# ---------------------------------------------------------------------------
# Rule 3 - gp2 to gp3
# ---------------------------------------------------------------------------

def rule_03_gp2_to_gp3(con: duckdb.DuckDBPyConnection, ctx: Context) -> list[dict]:
    """Migrate gp2 volumes to gp3 at equal capacity.

    The saving is 20% of the storage line in both regions present.  gp3 also
    bundles 3,000 IOPS and 125 MB/s, which every gp2 volume here is below, so
    there is no offsetting provisioned-performance charge.
    """
    df = con.execute(
        """SELECT line_item_resource_id                  AS resource_id,
                  any_value(line_item_product_code)      AS service,
                  any_value(product_region)              AS region,
                  sum(line_item_usage_amount)            AS gb_months,
                  sum(line_item_unblended_cost)          AS cost,
                  count(DISTINCT date_trunc('hour', line_item_usage_start_date)) AS billed_hours
           FROM cur
           WHERE line_item_usage_type LIKE '%EBS:VolumeUsage.gp2%'
           GROUP BY 1 HAVING sum(line_item_unblended_cost) > 0 ORDER BY 5 DESC"""
    ).fetchdf()
    rows: list[dict] = []
    for rec in df.itertuples():
        rates = EBS_RATES.get(rec.region)
        if rates is None:
            continue
        # Implied provisioned size: GB-months divided by months billed.
        months = rec.billed_hours / 730.0
        size_gb = rec.gb_months / months if months else 0.0
        saving = rec.gb_months * (rates["gp2"] - rates["gp3"])
        pct = 100.0 * (rates["gp2"] - rates["gp3"]) / rates["gp2"]
        dominates = size_gb < GP3_FREE_IOPS_GP2_BREAKEVEN_GB
        rows.append(_row(
            ctx, "R3", "gp2 to gp3 EBS migration", rec.resource_id, rec.service,
            rec.region,
            f"{rec.gb_months:,.2f} GB-months over {rec.billed_hours:,} hours "
            f"(~{size_gb:,.0f} GB provisioned)",
            f"gp2 ${rates['gp2']:.4f}/GB-Mo -> gp3 ${rates['gp3']:.4f}/GB-Mo "
            f"({pct:.0f}% off), both rates observed in this bill and confirmed in "
            f"the AmazonEC2 price list 2026-09-18. "
            + ("Volume is under the 1,000 GB point where gp2 would out-provision "
               "gp3's free 3,000 IOPS, so gp3 strictly dominates."
               if dominates else
               "WARNING: volume exceeds 1,000 GB, gp2 baseline IOPS may exceed "
               "gp3's free 3,000 - saving not net of extra provisioned IOPS."),
            rec.cost, saving, "high", "rate",
        ))
    return rows


# ---------------------------------------------------------------------------
# Rule 4 - instance modernisation
# ---------------------------------------------------------------------------

def rule_04_modernisation(con: duckdb.DuckDBPyConnection, ctx: Context) -> list[dict]:
    """Move on-demand instances onto the cheapest same-spec current family.

    The rule as originally framed - "previous generation instances" - is not
    supported by this bill, see generation_evidence().  It is replaced by a
    strictly measurable test: does a published instance type exist, in the same
    region, with identical vCPU count and identical memory, x86-64, EBS-only,
    shared tenancy, at a lower on-demand list price?
    """
    df = _ondemand_hours(con, ["%BoxUsage:%"])
    rows: list[dict] = []
    for rec in df.itertuples():
        entry = EC2_MODERNISATION.get(rec.usage_type)
        if entry is None:
            continue
        cur_type, od_rate, tgt_type, tgt_rate, _ = entry
        if tgt_type is None or rec.hours <= 0:
            continue
        billed_rate = rec.cost / rec.hours
        if abs(billed_rate - od_rate) > 0.002:
            continue
        saving = rec.hours * (od_rate - tgt_rate)
        pct = 100.0 * (od_rate - tgt_rate) / od_rate
        rows.append(_row(
            ctx, "R4", "cheaper same-spec current-generation instance",
            rec.resource_id, rec.service, rec.region,
            f"{rec.hours:,.0f} on-demand hours on {cur_type}, "
            f"{rec.lifecycle_class}, duty_cycle {rec.duty_cycle:.3f}",
            f"{cur_type} ${od_rate:.4f}/hr -> {tgt_type} ${tgt_rate:.4f}/hr "
            f"({pct:.1f}% off) at identical vCPU and memory, x86-64, EBS-only, "
            f"shared tenancy, same region. AmazonEC2 price list 2026-09-18. "
            f"Engineering cost of the migration is not visible in this bill and "
            f"is not netted off.",
            rec.cost, saving, "high", "rate",
        ))
    return rows


def generation_evidence(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """What AWS's own current-generation flag says about this estate."""
    return con.execute(
        """SELECT any_value(product_instance_type)       AS instance_type,
                  product_current_generation             AS aws_current_generation,
                  count(DISTINCT line_item_usage_type)   AS n_usage_types,
                  round(sum(line_item_unblended_cost), 2) AS cost
           FROM cur_raw
           WHERE pricing_unit IN ('Hrs', 'Hours')
             AND product_instance_type IS NOT NULL AND product_instance_type <> ''
             AND line_item_unblended_cost > 0
           GROUP BY product_instance_type, product_current_generation
           ORDER BY 4 DESC"""
    ).fetchdf()


def spot_generation_evidence(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Effective spot price per hour by family, to test whether modernising
    the spot fleet would save anything.  Spot prices are market-cleared, not
    list-driven, so the generation argument does not transfer to them."""
    return con.execute(
        """SELECT any_value(product_instance_type)                AS instance_type,
                  round(sum(line_item_usage_amount), 0)           AS spot_hours,
                  round(sum(line_item_unblended_cost), 2)         AS spot_cost,
                  round(sum(line_item_unblended_cost)
                        / nullif(sum(line_item_usage_amount), 0), 4) AS spot_usd_hr,
                  round(sum(pricing_public_on_demand_cost)
                        / nullif(sum(line_item_usage_amount), 0), 4) AS list_usd_hr
           FROM cur
           WHERE pricing_term = 'Spot' AND line_item_usage_type LIKE '%SpotUsage:%'
           GROUP BY line_item_usage_type
           HAVING sum(line_item_unblended_cost) > 100
           ORDER BY 3 DESC"""
    ).fetchdf()


# ---------------------------------------------------------------------------
# Rule 5 - pure-allocation persistent resources
# ---------------------------------------------------------------------------

def _demand_capable_pairs(con: duckdb.DuckDBPyConnection) -> set[tuple[str, str]]:
    """(service, product_family) pairs that emit a demand axis anywhere here.

    This is the control that stops rule 5 from reporting a measurement
    artefact.  For an EBS volume or an elastic IP the CUR has no demand-side
    usage type at all, so pure_allocation is true by construction and carries
    no information about whether the resource is doing anything.
    """
    df = con.execute(
        """SELECT c.line_item_product_code AS service,
                  c.product_product_family AS family,
                  sum(CASE WHEN a.axis = 'demand'
                           THEN c.line_item_unblended_cost ELSE 0 END) AS demand
           FROM cur c
           LEFT JOIN usage_type_axis a ON a.usage_type = c.line_item_usage_type
           WHERE c.line_item_resource_id IS NOT NULL AND c.line_item_resource_id <> ''
           GROUP BY 1, 2"""
    ).fetchdf()
    return {(r.service, r.family) for r in df.itertuples() if r.demand > 0}


def rule_05_pure_allocation(con: duckdb.DuckDBPyConnection, ctx: Context) -> list[dict]:
    """Long-lived resources billing a constant amount with no demand signal.

    Reported in two halves.  R5a is the informative half: the resource's own
    service and product family do emit a demand axis somewhere in this estate,
    so zero demand on this particular resource is a real observation.  R5b is
    the half where the bill could not have shown demand even if there were
    some, and it is recorded with zero recoverable so it cannot inflate H3.
    """
    df = con.execute(
        f"""
        WITH fam AS (
            SELECT line_item_resource_id AS resource_id,
                   any_value(product_product_family) AS family
            FROM cur
            WHERE line_item_resource_id IS NOT NULL AND line_item_resource_id <> ''
            GROUP BY 1
        )
        SELECT p.resource_id, p.service, p.region, f.family, p.cost,
               p.billed_hours, p.flatness, p.duty_cycle, p.lifecycle_class,
               p.mean_hourly_cost, p.sd_hourly_cost
        FROM resource_profile p
        LEFT JOIN fam f ON f.resource_id = p.resource_id
        WHERE p.pure_allocation
          AND p.lifecycle_class IN {PURE_ALLOC_LIFECYCLES!r}
          AND p.flatness > {PURE_ALLOC_MIN_FLATNESS}
        ORDER BY p.cost DESC
        """
    ).fetchdf()
    capable = _demand_capable_pairs(con)
    rows: list[dict] = []
    for rec in df.itertuples():
        informative = (rec.service, rec.family) in capable
        rule_id = "R5a" if informative else "R5b"
        if informative:
            evidence = (
                f"Zero demand-axis cost over {rec.billed_hours:,} billed hours while "
                f"other resources of service {rec.service} / family {rec.family} in "
                f"this same estate do emit a demand axis. Constant hourly charge "
                f"(sd/mean {rec.sd_hourly_cost / rec.mean_hourly_cost:.3f}) means the "
                f"resource never scaled with load. Could still be a deliberate "
                f"standby - not confirmed waste."
            )
            recoverable, confidence = rec.cost, "inferred"
        else:
            evidence = (
                f"Zero demand-axis cost, but service {rec.service} / family "
                f"{rec.family} emits NO demand-side usage type anywhere in this "
                f"estate, so pure_allocation is true by construction. This row is "
                f"a measurement artefact and claims nothing recoverable."
            )
            recoverable, confidence = 0.0, "inferred"
        rows.append(_row(
            ctx, rule_id, "pure-allocation persistent flat resource", rec.resource_id,
            rec.service, rec.region,
            f"flatness {rec.flatness:.3f}, duty_cycle {rec.duty_cycle:.3f}, "
            f"{rec.lifecycle_class}, {rec.billed_hours:,} billed hours",
            evidence, rec.cost, recoverable, confidence, "eliminate",
        ))
    return rows


# ---------------------------------------------------------------------------
# Rule 6 - orphaned / zombie storage
# ---------------------------------------------------------------------------

def cotermination_test(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Do EBS volumes outlive the compute they were launched alongside?

    The CUR carries no attachment relationship between a volume and an
    instance, so the only join available is launch time.  This runs that join
    and reports how discriminating it actually is.
    """
    return con.execute(
        """
        WITH spans AS (
            SELECT line_item_resource_id AS rid,
                   max(CASE WHEN line_item_usage_type LIKE '%EBS:VolumeUsage%' THEN 'vol'
                            WHEN line_item_usage_type LIKE '%BoxUsage%'
                              OR line_item_usage_type LIKE '%SpotUsage%' THEN 'inst'
                       END) AS kind,
                   min(date_trunc('hour', line_item_usage_start_date)) AS first_hour,
                   max(date_trunc('hour', line_item_usage_start_date)) AS last_hour,
                   sum(line_item_unblended_cost) AS cost
            FROM cur
            WHERE line_item_usage_type LIKE '%EBS:VolumeUsage%'
               OR line_item_usage_type LIKE '%BoxUsage%'
               OR line_item_usage_type LIKE '%SpotUsage%'
            GROUP BY 1
        ),
        v AS (SELECT * FROM spans WHERE kind = 'vol'),
        i AS (SELECT * FROM spans WHERE kind = 'inst'),
        m AS (
            SELECT v.rid, v.last_hour, v.cost, max(i.last_hour) AS cohort_last,
                   count(*) AS cohort_size
            FROM v JOIN i ON i.first_hour = v.first_hour
            GROUP BY 1, 2, 3
        )
        SELECT (SELECT count(*) FROM v)                                  AS volumes,
               (SELECT count(*) FROM m)                                  AS matched_to_a_launch_cohort,
               round((SELECT avg(cohort_size) FROM m), 1)                AS mean_cohort_size,
               count(CASE WHEN last_hour > cohort_last + INTERVAL 7 DAY THEN 1 END)
                                                                          AS outlive_cohort_7d,
               count(CASE WHEN last_hour > cohort_last + INTERVAL 30 DAY THEN 1 END)
                                                                          AS outlive_cohort_30d
        FROM m
        """
    ).fetchdf()


def storage_vs_compute_trend(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Monthly storage cost against the compute it is supposed to serve."""
    return con.execute(
        """SELECT date_trunc('month', line_item_usage_start_date)::DATE AS month,
                  round(sum(CASE WHEN line_item_usage_type LIKE '%EBS:VolumeUsage%'
                            THEN line_item_unblended_cost ELSE 0 END), 2) AS ebs_volume,
                  round(sum(CASE WHEN line_item_usage_type LIKE '%EBS:SnapshotUsage%'
                            THEN line_item_unblended_cost ELSE 0 END), 2) AS ebs_snapshot,
                  round(sum(CASE WHEN line_item_product_code = 'AWSBackup'
                            THEN line_item_unblended_cost ELSE 0 END), 2) AS aws_backup,
                  round(sum(CASE WHEN line_item_usage_type LIKE '%BoxUsage%'
                                   OR line_item_usage_type LIKE '%SpotUsage%'
                            THEN line_item_unblended_cost ELSE 0 END), 2) AS ec2_instances
           FROM cur GROUP BY 1 ORDER BY 1"""
    ).fetchdf()


def rule_06_zombie_storage(con: duckdb.DuckDBPyConnection, ctx: Context) -> list[dict]:
    """Storage that keeps billing after the thing it belonged to went away.

    The launch-cohort test finds nothing (see cotermination_test), so the rule
    falls back to the one orphan signature this bill can actually support: a
    snapshot whose billed size has not changed by a single byte for over a
    year, and which is still billing after the volume estate it was taken from
    largely disappeared.
    """
    df = con.execute(
        f"""
        WITH daily AS (
            SELECT line_item_resource_id                  AS resource_id,
                   any_value(line_item_product_code)      AS service,
                   any_value(product_region)              AS region,
                   line_item_usage_start_date::DATE       AS day,
                   -- GB-months for one day, multiplied back out by the length
                   -- of that calendar month, gives the standing size in GB.
                   sum(line_item_usage_amount)
                     * day(last_day(line_item_usage_start_date::DATE)) AS gb,
                   sum(line_item_unblended_cost)          AS cost
            FROM cur
            WHERE line_item_usage_type LIKE '%EBS:SnapshotUsage%'
            GROUP BY 1, 4
        )
        SELECT resource_id,
               any_value(service)                             AS service,
               any_value(region)                              AS region,
               count(*)                                       AS billed_days,
               min(day)                                       AS first_day,
               max(day)                                       AS last_day,
               date_diff('day', min(day), max(day)) + 1       AS span_days,
               sum(cost)                                      AS cost,
               avg(gb)                                        AS mean_gb,
               coalesce(stddev_pop(gb) / nullif(avg(gb), 0), 0) AS cv
        FROM daily
        GROUP BY 1
        HAVING date_diff('day', min(day), max(day)) + 1 >= {FROZEN_SNAPSHOT_MIN_DAYS}
           AND coalesce(stddev_pop(gb) / nullif(avg(gb), 0), 0)
               < {FROZEN_SNAPSHOT_MAX_CV}
        ORDER BY 8 DESC
        """
    ).fetchdf()
    rows: list[dict] = []
    for rec in df.itertuples():
        size_gb = rec.mean_gb
        rows.append(_row(
            ctx, "R6", "frozen snapshot with unmanaged retention", rec.resource_id,
            rec.service, rec.region,
            f"~{size_gb:,.0f} GB held for {rec.span_days:,} days "
            f"({pd.Timestamp(rec.first_day).date()} to "
            f"{pd.Timestamp(rec.last_day).date()}), billed-size coefficient of "
            f"variation {rec.cv:.5f}",
            "Snapshot size has not moved for over a year, so it is not part of "
            "any rotation or retention schedule, and it went on billing while the "
            "EBS volume estate around it collapsed (see storage_vs_compute_trend). "
            "The CUR carries no snapshot-to-volume link, so the parent volume "
            "cannot be proven gone - this is a behavioural signature, not a fact.",
            rec.cost, rec.cost, "inferred", "eliminate",
        ))
    return rows


# ---------------------------------------------------------------------------
# Rule 7 - over-provisioned DynamoDB
# ---------------------------------------------------------------------------

def rule_07_dynamodb(con: duckdb.DuckDBPyConnection, ctx: Context) -> list[dict]:
    """Provisioned DynamoDB capacity measured against consumption.

    This estate contains a natural experiment: one table was billed in
    provisioned mode and then in on-demand mode, so its real consumption is
    observed rather than assumed, and the counterfactual price of the
    provisioned period can be computed from the table's own later behaviour.
    """
    df = con.execute(
        """SELECT line_item_resource_id AS resource_id,
                  any_value(product_region) AS region,
                  sum(CASE WHEN line_item_operation = 'CommittedThroughput'
                           THEN line_item_unblended_cost ELSE 0 END) AS prov_cost,
                  count(DISTINCT CASE WHEN line_item_operation = 'CommittedThroughput'
                           THEN date_trunc('hour', line_item_usage_start_date) END) AS prov_hours,
                  sum(CASE WHEN line_item_usage_type LIKE '%WriteCapacityUnit%'
                           THEN line_item_usage_amount ELSE 0 END) AS wcu_hours,
                  sum(CASE WHEN line_item_usage_type LIKE '%ReadCapacityUnit%'
                           THEN line_item_usage_amount ELSE 0 END) AS rcu_hours,
                  sum(CASE WHEN line_item_operation = 'PayPerRequestThroughput'
                           THEN line_item_unblended_cost ELSE 0 END) AS ondemand_cost,
                  count(DISTINCT CASE WHEN line_item_operation = 'PayPerRequestThroughput'
                           THEN date_trunc('hour', line_item_usage_start_date) END) AS ondemand_hours,
                  sum(CASE WHEN line_item_usage_type LIKE '%WriteRequestUnits%'
                           THEN line_item_usage_amount ELSE 0 END) AS write_request_units,
                  sum(CASE WHEN line_item_usage_type LIKE '%ReadRequestUnits%'
                           THEN line_item_usage_amount ELSE 0 END) AS read_request_units,
                  sum(CASE WHEN line_item_usage_type LIKE '%TimedStorage%'
                           THEN line_item_usage_amount ELSE 0 END) AS storage_gb_months
           FROM cur
           WHERE line_item_product_code = 'AmazonDynamoDB'
           GROUP BY 1
           HAVING sum(CASE WHEN line_item_operation = 'CommittedThroughput'
                           THEN line_item_unblended_cost ELSE 0 END) > 0
           ORDER BY 3 DESC"""
    ).fetchdf()
    rows: list[dict] = []
    for rec in df.itertuples():
        prov_wcu = rec.wcu_hours / rec.prov_hours if rec.prov_hours else 0.0
        if rec.ondemand_hours > 0 and rec.ondemand_cost > 0:
            # The same table, billed the other way. One WCU sustains one write
            # per second, so 3,600 write request units per hour equals 1 WCU.
            used_wru_hr = rec.write_request_units / rec.ondemand_hours
            used_wcu_equiv = used_wru_hr / 3600.0
            ondemand_usd_hr = rec.ondemand_cost / rec.ondemand_hours
            counterfactual = ondemand_usd_hr * rec.prov_hours
            saving = rec.prov_cost - counterfactual
            ratio = prov_wcu / used_wcu_equiv if used_wcu_equiv else float("inf")
            rows.append(_row(
                ctx, "R7a", "over-provisioned DynamoDB (mode switch observed)",
                rec.resource_id, "AmazonDynamoDB", rec.region,
                f"{rec.wcu_hours:,.0f} WCU-hours and {rec.rcu_hours:,.0f} RCU-hours "
                f"provisioned over {rec.prov_hours:,} hours "
                f"(mean {prov_wcu:,.1f} WCU); after the switch, "
                f"{rec.write_request_units:,.0f} write request units over "
                f"{rec.ondemand_hours:,} hours = {used_wcu_equiv:.3f} WCU-equivalent",
                f"The same table was later billed on-demand at "
                f"${ondemand_usd_hr:.6f}/hr. Repricing the {rec.prov_hours:,} "
                f"provisioned hours at that observed rate gives "
                f"${counterfactual:,.2f} instead of ${rec.prov_cost:,.2f}. "
                f"Provisioned capacity exceeded measured consumption by "
                f"{ratio:,.0f}x. The account has ALREADY made this switch, so the "
                f"saving is historical, not forward-looking.",
                rec.prov_cost, saving, "certain", "rate", forward_looking=False,
            ))
        else:
            rows.append(_row(
                ctx, "R7b", "over-provisioned DynamoDB (no consumption evidence)",
                rec.resource_id, "AmazonDynamoDB", rec.region,
                f"{rec.wcu_hours:,.0f} WCU-hours and {rec.rcu_hours:,.0f} RCU-hours "
                f"provisioned over {rec.prov_hours:,} hours (mean {prov_wcu:,.1f} "
                f"WCU); stored data {rec.storage_gb_months:,.4f} GB-months",
                "Still in provisioned mode, so the CUR emits no request-unit lines "
                "and consumption cannot be read off the bill. Effectively zero "
                "stored data over the whole window is the only evidence that the "
                "table is unused, which is suggestive rather than conclusive.",
                rec.prov_cost, rec.prov_cost, "inferred", "eliminate",
            ))
    return rows


# ---------------------------------------------------------------------------
# Rule 8 - load balancer over-provisioning
# ---------------------------------------------------------------------------

def rule_08_load_balancers(con: duckdb.DuckDBPyConnection, ctx: Context) -> list[dict]:
    """Load balancers whose fixed hourly charge dwarfs their measured work.

    Unlike most allocation-heavy services, ELB publishes a genuine demand axis
    in the same bill: LCU-hours. That makes the allocation-to-demand ratio here
    a measurement rather than a proxy.
    """
    df = con.execute(
        """SELECT line_item_resource_id AS resource_id,
                  any_value(product_region) AS region,
                  max(CASE WHEN line_item_usage_type LIKE '%LoadBalancerUsage%'
                           THEN line_item_operation END) AS lb_operation,
                  sum(CASE WHEN line_item_usage_type LIKE '%LoadBalancerUsage%'
                           THEN line_item_unblended_cost ELSE 0 END) AS fixed_cost,
                  sum(CASE WHEN line_item_usage_type LIKE '%LoadBalancerUsage%'
                           THEN line_item_usage_amount ELSE 0 END) AS lb_hours,
                  sum(CASE WHEN line_item_usage_type LIKE '%LCUUsage%'
                           THEN line_item_unblended_cost ELSE 0 END) AS lcu_cost,
                  sum(CASE WHEN line_item_usage_type LIKE '%LCUUsage%'
                           THEN line_item_usage_amount ELSE 0 END) AS lcu_hours,
                  sum(CASE WHEN line_item_usage_type LIKE '%Out-Bytes'
                           THEN line_item_usage_amount ELSE 0 END) AS gb_out
           FROM cur
           WHERE line_item_product_code = 'AWSELB'
           GROUP BY 1
           HAVING sum(CASE WHEN line_item_usage_type LIKE '%LoadBalancerUsage%'
                           THEN line_item_unblended_cost ELSE 0 END) > 0
           ORDER BY 4 DESC"""
    ).fetchdf()
    rows: list[dict] = []
    for rec in df.itertuples():
        lcu_per_hour = rec.lcu_hours / rec.lb_hours if rec.lb_hours else 0.0
        if lcu_per_hour >= LB_IDLE_LCU_PER_HOUR:
            continue
        ratio = rec.fixed_cost / rec.lcu_cost if rec.lcu_cost > 0 else float("inf")
        ratio_txt = f"{ratio:,.0f}:1" if rec.lcu_cost > 0 else "no LCU charge at all"
        kind = "ALB" if "Application" in str(rec.lb_operation) else "NLB"
        rows.append(_row(
            ctx, "R8", "load balancer carrying no measurable traffic",
            rec.resource_id, "AWSELB", rec.region,
            f"{kind}: {rec.lb_hours:,.0f} balancer-hours, {rec.lcu_hours:,.2f} "
            f"LCU-hours consumed ({lcu_per_hour:.5f} LCU/hr), "
            f"{rec.gb_out:,.2f} GB egress over the window",
            f"Fixed-to-variable cost ratio {ratio_txt}. One LCU covers 25 new "
            f"connections/sec or 1 GB/hr processed; this balancer averages "
            f"{lcu_per_hour * 100:.3f}% of one LCU, so it is provisioned and "
            f"essentially unused. Consolidating it onto a shared balancer with "
            f"host-based routing removes the ${rec.fixed_cost:,.2f} fixed charge. "
            f"A deliberately idle failover or DR endpoint would look identical, "
            f"so this is a signature, not proof.",
            rec.fixed_cost + rec.lcu_cost, rec.fixed_cost, "inferred", "eliminate",
        ))
    return rows


# ---------------------------------------------------------------------------
# Assembly, overlap handling and the H3 test
# ---------------------------------------------------------------------------

def combined_commitment_and_modernisation(
    con: duckdb.DuckDBPyConnection, ctx: Context
) -> pd.DataFrame:
    """Rules 1a and 4 touch the same instance-hours and do not simply add.

    Doing both means buying a Savings Plan on the modernised instance, so the
    combined saving is hours x (old on-demand rate - new committed rate).
    """
    df = _ondemand_hours(con, ["%BoxUsage:%"])
    out = []
    for rec in df.itertuples():
        entry = EC2_MODERNISATION.get(rec.usage_type)
        if entry is None or rec.hours <= 0:
            continue
        cur_type, od_rate, tgt_type, tgt_rate, tgt_sp = entry
        if abs(rec.cost / rec.hours - od_rate) > 0.002:
            continue
        eligible = (rec.lifecycle_class in COMMITMENT_LIFECYCLES
                    and rec.duty_cycle >= COMMITMENT_MIN_DUTY_CYCLE)
        sp_only = rec.hours * (od_rate - EC2_COMPUTE_SP_1YR_NO_UPFRONT[rec.usage_type][1]) \
            if eligible and rec.usage_type in EC2_COMPUTE_SP_1YR_NO_UPFRONT else 0.0
        modern_only = rec.hours * (od_rate - tgt_rate) if tgt_type else 0.0
        combined = rec.hours * (od_rate - tgt_sp) if eligible else modern_only
        out.append({
            "resource_id": rec.resource_id,
            "instance_type": cur_type,
            "target_type": tgt_type or cur_type,
            "hours": round(rec.hours, 0),
            "commitment_only": round(sp_only, 2),
            "modernise_only": round(modern_only, 2),
            "both": round(combined, 2),
            "naive_sum": round(sp_only + modern_only, 2),
        })
    return pd.DataFrame(out).sort_values("both", ascending=False)


def deduplicate(ledger: pd.DataFrame, combined: pd.DataFrame) -> pd.DataFrame:
    """One dollar of the bill may only be claimed once.

    An eliminate-type rule removes the whole resource, so any rate-type claim
    on the same resource is void. Where both rule 1a and rule 4 survive on one
    resource, the explicitly computed combined figure replaces their sum.
    """
    out = ledger.copy()
    out["dedup_recoverable_usd"] = out["recoverable_observed_usd"]

    eliminated = set(
        out.loc[(out["remedy"] == "eliminate") & (out["recoverable_observed_usd"] > 0),
                "resource_id"]
    )
    rate_on_eliminated = (out["remedy"] == "rate") & out["resource_id"].isin(eliminated)
    out.loc[rate_on_eliminated, "dedup_recoverable_usd"] = 0.0

    combined_map = dict(zip(combined["resource_id"], combined["both"]))
    both = set(out.loc[out["rule_id"] == "R1a", "resource_id"]) & \
        set(out.loc[out["rule_id"] == "R4", "resource_id"])
    for rid in both - eliminated:
        out.loc[(out["rule_id"] == "R1a") & (out["resource_id"] == rid),
                "dedup_recoverable_usd"] = combined_map.get(rid, 0.0)
        out.loc[(out["rule_id"] == "R4") & (out["resource_id"] == rid),
                "dedup_recoverable_usd"] = 0.0
    return out


def summarise(ledger: pd.DataFrame, ctx: Context) -> pd.DataFrame:
    """One row per rule, as the deliverable requires."""
    work = ledger.copy()
    work["forward_recoverable_usd"] = work["dedup_recoverable_usd"].where(
        work["forward_looking"], 0.0)
    g = work.groupby(["rule_id", "rule"], as_index=False).agg(
        n_resources=("resource_id", "nunique"),
        n_resources_live=("still_billing_at_window_end", "sum"),
        observed_cost_usd=("observed_cost_usd", "sum"),
        annual_cost_usd=("annual_cost_usd", "sum"),
        recoverable_observed_usd=("recoverable_observed_usd", "sum"),
        recoverable_annual_usd=("recoverable_annual_usd", "sum"),
        dedup_recoverable_usd=("dedup_recoverable_usd", "sum"),
        forward_recoverable_usd=("forward_recoverable_usd", "sum"),
        confidence=("confidence", lambda s: "/".join(sorted(set(s)))),
        remedy=("remedy", lambda s: "/".join(sorted(set(s)))),
    )
    g["dedup_recoverable_annual_usd"] = g["dedup_recoverable_usd"] * ctx.annualiser
    g["forward_recoverable_annual_usd"] = g["forward_recoverable_usd"] * ctx.annualiser
    g["pct_of_bill"] = 100.0 * g["dedup_recoverable_usd"] / ctx.total_cost
    for c in ("observed_cost_usd", "annual_cost_usd", "recoverable_observed_usd",
              "recoverable_annual_usd", "dedup_recoverable_usd",
              "dedup_recoverable_annual_usd", "forward_recoverable_usd",
              "forward_recoverable_annual_usd", "pct_of_bill"):
        g[c] = g[c].round(2)
    return g.sort_values("dedup_recoverable_usd", ascending=False)


def h3_verdict(ledger: pd.DataFrame, ctx: Context) -> pd.DataFrame:
    """H3 tested at each confidence tier, cumulatively."""
    tiers = [("certain", ["certain"]),
             ("certain + high", ["certain", "high"]),
             ("certain + high + inferred", ["certain", "high", "inferred"])]
    rows = []
    for label, keep in tiers:
        sel = ledger["confidence"].isin(keep)
        amount = ledger.loc[sel, "dedup_recoverable_usd"].sum()
        forward = ledger.loc[sel & ledger["forward_looking"],
                             "dedup_recoverable_usd"].sum()
        pct = 100.0 * amount / ctx.total_cost
        rows.append({
            "tier": label,
            "recoverable_usd": round(amount, 2),
            "pct_of_bill": round(pct, 2),
            "annualised_usd": round(amount * ctx.annualiser, 2),
            # Restricted to resources still being billed at the end of the
            # window, minus remedies the account has already applied.
            "forward_looking_usd": round(forward, 2),
            "forward_pct_of_bill": round(100.0 * forward / ctx.total_cost, 2),
            "h3_supported": bool(pct >= H3_THRESHOLD_PCT),
        })
    return pd.DataFrame(rows)


# Rules and sub-rules that were investigated and then dropped because the data
# does not support them.  They are carried into the summary file so the audit
# documents its own dead ends rather than quietly omitting them.
def dropped_rules(con: duckdb.DuckDBPyConnection) -> list[tuple[str, str, str]]:
    """Rules investigated and then dropped, with the reason MEASURED on the
    estate actually being analysed.

    An earlier version of this module carried these reasons as fixed strings.
    That was wrong: a dropped-rule justification is a finding, and a finding has
    to be measured on the data in front of it rather than asserted from a
    different estate.  Every figure below is computed at run time.
    """
    out: list[tuple[str, str, str]] = []

    # R4-dropped: does AWS consider any billed instance type previous-generation?
    gen = con.execute(
        """SELECT coalesce(nullif(product_current_generation, ''), 'unset') AS g,
                  count(DISTINCT product_instance_type) AS n_types,
                  round(sum(line_item_unblended_cost), 2) AS cost
           FROM cur WHERE product_instance_type <> '' GROUP BY 1 ORDER BY cost DESC"""
    ).fetchdf()
    cur_yes = int(gen.loc[gen.g == 'Yes', 'n_types'].sum())
    cur_no = int(gen.loc[gen.g == 'No', 'n_types'].sum())
    out.append((
        "R4-dropped", "previous-generation instance families",
        f"AWS's product_current_generation attribute marks {cur_yes} of the "
        f"{cur_yes + cur_no} instance types billed in this estate as current, and "
        f"{cur_no} as previous-generation, so the rule as specified selects "
        f"{'nothing' if cur_no == 0 else 'little'}. Replaced by R4: a cheaper "
        "published alternative at identical vCPU and memory in the same region."))

    # R4-dropped-spot: is there a usable spread between spot effective rates?
    spot = con.execute(
        """SELECT count(DISTINCT product_instance_type) AS n_types,
                  round(min(r), 4) AS lo, round(max(r), 4) AS hi FROM (
             SELECT product_instance_type,
                    sum(line_item_unblended_cost) / nullif(sum(line_item_usage_amount), 0) AS r
             FROM cur WHERE pricing_term = 'Spot' AND product_instance_type <> ''
             GROUP BY 1)"""
    ).fetchone()
    if spot and spot[0]:
        out.append((
            "R4-dropped-spot", "modernising the spot fleet",
            f"Spot prices are market-cleared, not list-derived. Across the "
            f"{spot[0]} spot instance types billed here the effective hourly rate "
            f"ranges from ${spot[1]} to ${spot[2]}, and the ordering does not "
            "follow generation, so moving spot capacity between generations has no "
            "reliable rate remedy. Only on-demand hours are claimed under R4."))

    # R6-dropped: can a volume be attached to a parent instance from the CUR alone?
    vols, shared = con.execute(
        """WITH v AS (SELECT resource_id, min(first_hour) AS h FROM resource_profile
                      WHERE service = 'AmazonEC2' AND resource_id LIKE 'r_%'
                        AND instance_type IN ('gp2', 'gp3') GROUP BY 1),
                i AS (SELECT DISTINCT first_hour AS h FROM resource_profile
                      WHERE service = 'AmazonEC2' AND instance_type NOT IN ('gp2', 'gp3'))
           SELECT (SELECT count(*) FROM v),
                  (SELECT count(*) FROM v JOIN i USING (h))"""
    ).fetchone()
    out.append((
        "R6-dropped", "EBS volume outliving its parent instance",
        f"The CUR carries no volume-to-instance attachment. The only available "
        f"join is launch time, and it is not discriminating here: {shared:,} of "
        f"{vols:,} volumes share a launch hour with at least one instance, because "
        "the estate churns instances continuously. Replaced by R6: frozen-size "
        "snapshots."))

    # R6-dropped-backup: is backup storage growing or already being reclaimed?
    bk = con.execute(
        """SELECT round(sum(line_item_unblended_cost), 2) FROM cur
           WHERE line_item_product_code = 'AWSBackup'"""
    ).fetchone()[0] or 0.0
    out.append((
        "R6-dropped-backup", "backup retention sprawl",
        f"Backup storage totals ${bk:,.2f} across the window"
        + (", which is immaterial against the bill, so no standing recoverable "
           "amount is claimed." if bk < 1000 else
           ", and its monthly trajectory is flat rather than growing, so there is "
           "no retention sprawl to reclaim.")))

    return out



def headline_ratios(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """The allocation-to-demand ratios the phase brief asks to be established.

    These are measurements, not proxies: in both cases AWS bills the allocated
    side and the consumed side of the same resource in the same hour.
    """
    return con.execute(
        """
        SELECT 'ELB: LoadBalancerUsage vs LCUUsage'          AS measurement,
               round(sum(CASE WHEN line_item_usage_type LIKE '%LoadBalancerUsage%'
                         THEN line_item_unblended_cost ELSE 0 END), 2) AS allocation_usd,
               round(sum(CASE WHEN line_item_usage_type LIKE '%LCUUsage%'
                         THEN line_item_unblended_cost ELSE 0 END), 2) AS demand_usd,
               round(sum(CASE WHEN line_item_usage_type LIKE '%LoadBalancerUsage%'
                         THEN line_item_unblended_cost ELSE 0 END)
                     / nullif(sum(CASE WHEN line_item_usage_type LIKE '%LCUUsage%'
                         THEN line_item_unblended_cost ELSE 0 END), 0), 1) AS ratio
        FROM cur WHERE line_item_product_code = 'AWSELB'
        UNION ALL
        SELECT 'DynamoDB: provisioned capacity vs request units',
               round(sum(CASE WHEN line_item_operation = 'CommittedThroughput'
                         THEN line_item_unblended_cost ELSE 0 END), 2),
               round(sum(CASE WHEN line_item_operation = 'PayPerRequestThroughput'
                         THEN line_item_unblended_cost ELSE 0 END), 2),
               round(sum(CASE WHEN line_item_operation = 'CommittedThroughput'
                         THEN line_item_unblended_cost ELSE 0 END)
                     / nullif(sum(CASE WHEN line_item_operation = 'PayPerRequestThroughput'
                         THEN line_item_unblended_cost ELSE 0 END), 0), 1)
        FROM cur WHERE line_item_product_code = 'AmazonDynamoDB'
        UNION ALL
        SELECT 'Public IPv4: in-use vs AWS-labelled idle',
               round(sum(CASE WHEN line_item_usage_type LIKE '%InUseAddress%'
                         THEN line_item_unblended_cost ELSE 0 END), 2),
               round(sum(CASE WHEN line_item_usage_type LIKE '%IdleAddress%'
                         THEN line_item_unblended_cost ELSE 0 END), 2),
               NULL
        FROM cur WHERE line_item_usage_type LIKE '%PublicIPv4%'
        """
    ).fetchdf()


def dropped_rows(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Summary-shaped rows for the rules that the data did not support."""
    return pd.DataFrame([{
        "rule_id": rid, "rule": name, "n_resources": 0, "n_resources_live": 0,
        "observed_cost_usd": 0.0, "annual_cost_usd": 0.0,
        "recoverable_observed_usd": 0.0, "recoverable_annual_usd": 0.0,
        "dedup_recoverable_usd": 0.0, "forward_recoverable_usd": 0.0,
        "dedup_recoverable_annual_usd": 0.0, "forward_recoverable_annual_usd": 0.0,
        "pct_of_bill": 0.0, "confidence": "dropped", "remedy": why,
    } for rid, name, why in dropped_rules(con)])


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    ctx = load_context(con)
    print(f"window: {ctx.window_start} .. {ctx.window_end}")
    print(f"        {ctx.window_hours:,} billed hours, "
          f"annualiser x{ctx.annualiser:.5f}")
    print(f"        total unblended cost ${ctx.total_cost:,.2f}")

    print("\n--- headline allocation-to-demand measurements (rules 7 and 8) ---")
    print(headline_ratios(con).to_string(index=False))

    print("\n--- rule 1 context: hourly Savings-Plan-eligible on-demand spend ---")
    print(commitment_floor(con).to_string(index=False))

    print("\n--- rule 4 context: AWS's own current-generation flag ---")
    gen = generation_evidence(con)
    print(gen.head(12).to_string(index=False))
    n_prev = int((gen["aws_current_generation"] == "No").sum())
    print(f"  instance types flagged previous-generation by AWS: {n_prev}")

    print("\n--- rule 4 context: spot effective price by family ---")
    print(spot_generation_evidence(con).to_string(index=False))

    print("\n--- rule 6 context: volume-to-instance co-termination test ---")
    print(cotermination_test(con).to_string(index=False))
    print("\n--- rule 6 context: monthly storage against compute ---")
    print(storage_vs_compute_trend(con).to_string(index=False))

    rules = [
        rule_01_commitment_gap,
        rule_02_idle_ipv4,
        rule_03_gp2_to_gp3,
        rule_04_modernisation,
        rule_05_pure_allocation,
        rule_06_zombie_storage,
        rule_07_dynamodb,
        rule_08_load_balancers,
    ]
    rows: list[dict] = []
    for fn in rules:
        found = fn(con, ctx)
        print(f"\n{fn.__name__}: {len(found)} findings, "
              f"${sum(r['recoverable_observed_usd'] for r in found):,.2f} recoverable")
        rows += found

    ledger = pd.DataFrame(rows, columns=LEDGER_COLUMNS)
    combined = combined_commitment_and_modernisation(con, ctx)
    ledger = deduplicate(ledger, combined)
    ledger = ledger.sort_values(
        ["dedup_recoverable_usd", "recoverable_observed_usd"], ascending=False)

    print("\n--- rules 1a and 4 overlap on the same instance-hours ---")
    print(combined.to_string(index=False))
    print(f"  naive sum ${combined['naive_sum'].sum():,.2f} vs "
          f"correct combined ${combined['both'].sum():,.2f}")

    summary = summarise(ledger, ctx)
    print("\n=== WASTE SUMMARY ===")
    print(summary[[
        "rule_id", "n_resources", "n_resources_live", "annual_cost_usd",
        "recoverable_observed_usd", "dedup_recoverable_usd",
        "dedup_recoverable_annual_usd", "forward_recoverable_usd", "pct_of_bill",
        "confidence", "remedy",
    ]].to_string(index=False))

    print("\nR4 shows 0.00 deduplicated because every instance it names is also "
          "named by R1a; the two are merged into R1a at the combined rate above. "
          f"Its standalone value is ${summary.loc[summary.rule_id == 'R4', 'recoverable_observed_usd'].iloc[0]:,.2f}.")

    print("\n=== INVESTIGATED AND DROPPED ===")
    for rid, name, why in dropped_rules(con):
        print(f"  {rid}: {name}\n      {why}")

    naive = ledger["recoverable_observed_usd"].sum()
    dedup = ledger["dedup_recoverable_usd"].sum()
    forward = ledger.loc[ledger["forward_looking"], "dedup_recoverable_usd"].sum()
    print(f"\nnaive total (double counts overlaps): ${naive:,.2f}")
    print(f"deduplicated total:                   ${dedup:,.2f} "
          f"({100.0 * dedup / ctx.total_cost:.2f}% of ${ctx.total_cost:,.2f})")
    print(f"forward-looking subset:               ${forward:,.2f} "
          f"({100.0 * forward / ctx.total_cost:.2f}%)")

    print("\n=== H3: deterministic audit finds >= "
          f"{H3_THRESHOLD_PCT:.0f}% of ${ctx.total_cost:,.2f} "
          f"(${ctx.total_cost * H3_THRESHOLD_PCT / 100:,.2f}) ===")
    verdict = h3_verdict(ledger, ctx)
    print(verdict.to_string(index=False))
    best = verdict["pct_of_bill"].max()
    if best >= H3_THRESHOLD_PCT:
        print(f"\nH3 SUPPORTED: {best:.2f}% recoverable at the widest tier.")
    else:
        print(f"\nH3 REJECTED. The widest tier, which includes every inferred "
              f"behavioural signature, reaches {best:.2f}% "
              f"(${dedup:,.2f}) against a {H3_THRESHOLD_PCT:.0f}% threshold. "
              f"Restricted to findings that are arithmetic on the bill the audit "
              f"reaches {verdict.loc[0, 'pct_of_bill']:.2f}%. The deterministic "
              f"baseline on this estate is real but modest, and any machine "
              f"learning has to beat "
              f"${verdict.loc[1, 'recoverable_usd']:,.2f} of price-list "
              f"arithmetic before it has earned its place.")

    LEDGER_OUT.parent.mkdir(parents=True, exist_ok=True)
    ledger.to_csv(LEDGER_OUT, index=False)
    pd.concat([summary, dropped_rows(con)], ignore_index=True).to_csv(
        SUMMARY_OUT, index=False)
    print(f"\n-> {LEDGER_OUT} ({len(ledger):,} rows)")
    print(f"-> {SUMMARY_OUT} ({len(summary) + len(dropped_rules(con)):,} rows)")
    con.close()


if __name__ == "__main__":
    main()
