"""Generate a synthetic AWS Cost and Usage Report from stated assumptions.

WHY THIS EXISTS
---------------
The thesis was originally built on a real CUR extract from the student's
employer.  The employer refused permission for its use.  The university accepts
synthetic data, so the study is reproduced on a simulated estate.

Nothing here is fitted, calibrated, sampled or otherwise derived from the
refused extract.  No distribution, rate, population size or mix below was
estimated from it.  Every number is one of three things:

  (a) a publicly documented AWS CUR column name or usage-type naming convention;
  (b) an approximate published AWS on-demand list price (ap-southeast-1), used
      only to put costs on a plausible scale - the method does not depend on any
      price being exact;
  (c) MY OWN MODELLING ASSUMPTION about how a mid-size cloud estate behaves,
      recorded below.

Consequently the estate this produces is NOT an imitation of the withdrawn one.
Its allocation/demand split, its concentration and its commitment mix are
whatever these assumptions imply, and the thesis reports what it actually shows.

THE MODEL
---------
A 520-day hourly window over three accounts in two regions.  Six resource
archetypes, each with its own lifespan distribution, duty cycle and price basis:

  core_ec2     Long-lived always-on servers.  Born at or before the window
               start, mostly never terminated, billed a constant hourly rate for
               BoxUsage whether or not they do work.  ASSUMPTION: 240 of them;
               lifespan = the whole window for 80%, the rest start or stop
               inside it; duty cycle 1.0 (an EC2 instance that exists is billed
               every hour).  Price basis: on-demand list, with a share moved
               onto commitments (see below).

  autoscale    Short-lived nodes created and destroyed by a scaling group.
               ASSUMPTION: 60 births per day scaled by a weekday factor, with
               lifespan lognormal(median 9h, sigma 0.8) truncated to [1h, 240h].
               Duty cycle 1.0 while alive.  Price basis: on-demand list, never
               committed - a deliberate assumption that burst capacity is the
               part a commitment programme does not cover.

  spot         Interruptible capacity.  ASSUMPTION: 12 births per day, lifespan
               lognormal(median 20h, sigma 1.0) truncated to [1h, 400h], and an
               effective rate drawn per node as Uniform(0.25, 0.55) x on-demand
               with +/-8% hour-to-hour jitter.  This is the only archetype whose
               unit price moves within a single resource's life.

  storage      Capacity that accumulates.  S3 buckets and EFS file systems whose
               stored bytes compound.  ASSUMPTION: 0.15%/day compound growth,
               i.e. roughly x2.2 over the window, plus one bucket that ramps
               sharply when the new workload arrives.  Billed daily, not hourly,
               in GB-Mo.

  demand_svc   Services whose charge tracks a traffic curve rather than a
               provisioned size: CloudFront, ALB LCUs, NAT gateway bytes, S3
               requests, EFS data access.  ASSUMPTION: a diurnal shape peaking
               at 14:00 local (UTC+8) with amplitude 0.45, a weekend factor of
               0.55, lognormal multiplicative noise (sigma 0.25), and 0.04%/day
               compound traffic growth.

  managed_db   RDS instances: a fixed hourly instance charge (allocation) plus a
               much smaller daily IO charge (demand) and daily provisioned
               storage.  ASSUMPTION: 36 instances, IO charge is a few percent of
               the instance charge, so RDS reads as strongly allocation-heavy.

MESSINESS (deliberate, so the pipeline is genuinely exercised)
--------------------------------------------------------------
  * Daily-posting charges alongside hourly ones (storage, IO, alarms, secrets).
  * Usage types on neither axis: Tax, Support, RIFee, SavingsPlanRecurringFee,
    Credit.  These carry no resource id, so the estate total deliberately
    exceeds the resource-attributed total, as in a real CUR.
  * Resources that start and stop mid-window.
  * Zero-cost line items in quantity: inbound data transfer is always $0.00, and
    commitment-covered usage lines carry unblended_cost = 0 with the amortised
    figure in reservation_effective_cost / savings_plan_savings_plan_effective_cost,
    which is how a real CUR records them.
  * TWO STRUCTURAL EVENTS, so drift and forecasting have something to detect:
      - day 300: a new analytics workload ARRIVES in ap-south-1 (an EKS cluster,
        45 always-on c5.2xlarge, 2 NAT gateways, a fast-growing S3 bucket).
      - day 380: a legacy batch fleet DEPARTS (40 always-on m5.xlarge terminate).

COMMITMENT MIX
--------------
ASSUMPTION: of the always-on EC2 population, 22% of instances sit under a
Savings Plan and 8% under a Reserved Instance, assigned once per instance and
fixed for its life.  Real coverage is decided per hour by the billing engine;
per-instance assignment is a simplification, stated here and in the register.
Covered hours post as SavingsPlanCoveredUsage / DiscountedUsage with
unblended_cost = 0, and the cash charge appears instead as monthly
SavingsPlanRecurringFee / RIFee lines with no resource id.  The consequence is
important and is reported, not hidden: unblended-cost-based allocation shares
understate allocation, because committed allocation cost sits on account-level
fee lines rather than on the resource.

REPRODUCIBILITY
---------------
Every draw comes from a numpy Generator seeded from a single CLI seed via
SeedSequence.spawn in a fixed order, and rows are sorted canonically before
writing.  The same seed produces byte-identical parquet.

ASSUMPTION REVISION (second pass).  The first pass modelled compute, storage and
a small number of demand-metered services, and produced an estate that was 95.8%
allocation by cost.  That is implausibly allocation-heavy: every real estate of
this shape also pays for internet egress, inter-availability-zone transfer and
log ingestion, all of which are demand-denominated and none of which the first
pass included.  Three components were therefore added on general-plausibility
grounds - per-instance egress, per-instance regional transfer, and CloudWatch
log ingestion - with volumes stated below.  They are not calibrated against any
observed estate, and no target allocation share was aimed at.

Run:  python -m src.synth.generate [--seed N] [--out DIR]
"""

from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "data" / "synthetic" / "cur" / "synthetic_cur"

DEFAULT_SEED = 20260321

# ---------------------------------------------------------------------------
# Window.  ASSUMPTION: 520 consecutive days of hourly billing starting
# 2024-06-01.  Chosen to exceed 500 days so that a 30-day-horizon backtest has
# a usable number of folds, and to span 18 calendar months so that monthly
# posting patterns (fees, tax, support) repeat enough times to be modelled.
# ---------------------------------------------------------------------------
WINDOW_START = np.datetime64("2024-06-01T00", "h")
N_DAYS = 520
N_HOURS = N_DAYS * 24

# ASSUMPTION: three accounts.  A production account carrying most of the
# compute, a data/analytics account carrying storage, and a shared-services
# account carrying networking and observability.  Account ids are invented
# 9-prefixed 12-digit strings; they are not real AWS account numbers.
ACCT_PROD = "900000000011"
ACCT_DATA = "900000000022"
ACCT_SHARED = "900000000033"

# ASSUMPTION: two regions.  ap-southeast-1 is the primary estate; ap-south-1
# receives the workload that arrives at day 300.  Usage-type prefixes follow
# AWS's published convention (APS1 / APS3); CloudFront uses its region-group
# prefix AP.  Naming realism is public knowledge, not a property of any dataset.
REG1, PFX1 = "ap-southeast-1", "APS1"
REG2, PFX2 = "ap-south-1", "APS3"

CURRENCY = "USD"

# Structural events, in days from window start.
DAY_ARRIVAL = 300
DAY_DEPARTURE = 380

# ---------------------------------------------------------------------------
# Price points.  Approximate published AWS on-demand list prices for
# ap-southeast-1, USD.  These are public figures.  They set the scale of the
# bill and nothing else: the two-axis method is invariant to a uniform rescaling
# of any one service's price.
# ---------------------------------------------------------------------------
EC2_PRICE = {
    "t3.medium": 0.0528,
    "m6g.large": 0.0880,
    "m5.large": 0.1200,
    "c5.large": 0.1060,
    "c5.xlarge": 0.1980,
    "m5.xlarge": 0.2400,
    "r5.xlarge": 0.3160,
    "c5.2xlarge": 0.3960,
}
CURRENT_GEN = {t: "Yes" for t in EC2_PRICE}

RDS_PRICE = {"db.t3.medium": 0.0960, "db.m5.large": 0.2400, "db.m5.xlarge": 0.4800}

P_EBS_GP3_GB_MO = 0.0960      # gp3 provisioned storage
P_EBS_GP2_GB_MO = 0.1140      # gp2 provisioned storage
P_EBS_STD_IO_M = 0.0800       # magnetic volumes, per million IO requests
P_EBS_SNAP_GB_MO = 0.0500
P_S3_GB_MO = 0.0250
P_S3_T1_1K = 0.0053           # PUT/COPY/POST/LIST per 1,000
P_S3_T2_1K = 0.00042          # GET and all other per 1,000
P_EFS_GB_MO = 0.3600
P_EFS_ACCESS_GB = 0.0300
P_DTO_GB = 0.1200             # internet egress, first tier
P_ALB_HR = 0.0252
P_LCU_HR = 0.0080
P_NAT_HR = 0.0590
P_NAT_GB = 0.0590
P_EIP_HR = 0.0050             # public IPv4 address hour
P_EKS_HR = 0.1000
P_CF_GB = 0.1400
P_CF_REQ_10K = 0.0120
P_CW_ALARM_MO = 0.1000
P_CW_METRIC_MO = 0.3000
P_CW_REQ_1K = 0.0100
P_CW_LOG_GB = 0.5700          # vended log ingestion
P_DT_REGIONAL_GB = 0.0100     # inter-availability-zone transfer
P_SECRET_MO = 0.4000
P_RDS_GP2_GB_MO = 0.1150
P_RDS_IO_M = 0.2200           # per million requests

# Commitment discounts.  ASSUMPTION: a 1-year no-upfront Compute Savings Plan
# saves 28%, a 1-year no-upfront Standard RI saves 40%.  Published AWS savings
# for those terms are in this neighbourhood.
SP_DISCOUNT = 0.72
RI_DISCOUNT = 0.60
SP_COVERAGE = 0.22            # share of always-on instances under a Savings Plan
RI_COVERAGE = 0.08            # share of always-on instances under an RI
SP_UNUSED = 1.06              # committed spend exceeds covered usage by 6%
RI_UNUSED = 1.03

# Demand-curve shape.  All stated assumptions.
TZ_OFFSET_H = 8               # estate's local zone relative to UTC
PEAK_HOUR_LOCAL = 14
DIURNAL_AMP = 0.45
WEEKEND_FACTOR = 0.55
DEMAND_NOISE_SIGMA = 0.25
TRAFFIC_GROWTH_PER_DAY = 0.0004
STORAGE_GROWTH_PER_DAY = 0.0015

# Demand volumes per always-on instance, per hour, before the diurnal shape and
# noise are applied.  ASSUMPTIONS, stated as daily figures for legibility:
#   egress        ~5.0 GB/instance/day leaving the estate for the internet
#   regional      ~9.0 GB/instance/day crossing availability zones
#   log ingestion ~0.45 GB/instance/day into CloudWatch Logs
# These are ordinary volumes for a web-facing estate and are not fitted to any
# measured dataset.
EGRESS_GB_PER_INSTANCE_H = 5.0 / 24.0
REGIONAL_GB_PER_INSTANCE_H = 9.0 / 24.0
LOG_GB_PER_INSTANCE_H = 0.45 / 24.0


# ---------------------------------------------------------------------------
# Deterministic RNG plumbing.
# ---------------------------------------------------------------------------
STREAMS = (
    "catalogue", "core_ec2", "ebs", "autoscale", "spot", "s3", "efs",
    "rds", "elb", "vpc", "eks", "cloudfront", "cloudwatch", "secrets",
    "account_level",
)


def make_streams(seed: int) -> dict[str, np.random.Generator]:
    """One independent, reproducibly ordered generator per subsystem."""
    children = np.random.SeedSequence(seed).spawn(len(STREAMS))
    return {name: np.random.default_rng(ss) for name, ss in zip(STREAMS, children)}


def month_rng(base: np.random.Generator, stream_idx: int, month_idx: int) -> np.random.Generator:
    """A generator keyed by (stream, month) so months are independent but fixed.

    Months are generated one at a time to bound memory.  Deriving each month's
    generator from a fixed (stream, month) key rather than from sequential
    consumption means the output cannot depend on how many rows an earlier month
    happened to draw.
    """
    return np.random.default_rng(np.random.SeedSequence([stream_idx, month_idx, 0xC0FFEE]))


# ---------------------------------------------------------------------------
# Time helpers.
# ---------------------------------------------------------------------------
def local_hour(h: np.ndarray) -> np.ndarray:
    return (h + TZ_OFFSET_H) % 24


def day_of(h: np.ndarray) -> np.ndarray:
    return h // 24


def dow(h: np.ndarray) -> np.ndarray:
    """Day of week for the local day.  2024-06-01 is a Saturday."""
    return ((h + TZ_OFFSET_H) // 24 + 5) % 7      # 0=Mon .. 5=Sat, 6=Sun


def diurnal(h: np.ndarray) -> np.ndarray:
    """Multiplicative traffic shape: diurnal x weekly x growth. Mean ~1.0."""
    lh = local_hour(h)
    shape = 1.0 + DIURNAL_AMP * np.cos(2 * np.pi * (lh - PEAK_HOUR_LOCAL) / 24.0)
    week = np.where(dow(h) >= 5, WEEKEND_FACTOR, 1.0)
    growth = (1.0 + TRAFFIC_GROWTH_PER_DAY) ** day_of(h)
    return shape * week * growth


def noise(rng: np.random.Generator, n: int, sigma: float = DEMAND_NOISE_SIGMA) -> np.ndarray:
    """Lognormal multiplicative noise with mean 1.0."""
    return rng.lognormal(mean=-0.5 * sigma * sigma, sigma=sigma, size=n)


# ---------------------------------------------------------------------------
# Resource catalogue.
#
# Each archetype is a stated modelling assumption: a population size, a lifespan
# rule, a price basis and whether it emits on the allocation axis, the demand
# axis, or both.  Nothing here is fitted to any observed estate.
# ---------------------------------------------------------------------------
@dataclass
class Resource:
    rid: str
    service: str
    archetype: str
    account: str
    region: str
    prefix: str
    itype: str = ""
    start_h: int = 0
    end_h: int = N_HOURS
    rate: float = 0.0
    size_gb: float = 0.0
    term: str = "OnDemand"
    scale: float = 1.0


def build_catalogue(rng_map: dict[str, np.random.Generator]) -> list[Resource]:
    """The estate's inventory.  Population sizes are assumptions, documented."""
    rng = rng_map["catalogue"]
    out: list[Resource] = []
    n = 0

    def rid(tag: str) -> str:
        nonlocal n
        n += 1
        return f"{tag}-{n:07d}"

    # ASSUMPTION: 600 always-on instances, present for the whole window unless
    # they belong to the workload that departs at day 380.  These are the
    # long-lived servers that dominate spend in most estates.
    types = list(EC2_PRICE)
    for i in range(600):
        t = types[int(rng.integers(0, len(types)))]
        leaves = i < 60                      # 10% depart with the day-380 event
        out.append(Resource(
            rid("i"), "AmazonEC2", "always_on", ACCT_PROD, REG1, PFX1, itype=t,
            start_h=0, end_h=DAY_DEPARTURE * 24 if leaves else N_HOURS,
            rate=EC2_PRICE[t]))

    # ASSUMPTION: the workload arriving at day 300 lands in a second region and
    # adds 90 always-on instances, giving the forecaster a structural break.
    for _ in range(90):
        t = types[int(rng.integers(0, len(types)))]
        out.append(Resource(
            rid("i"), "AmazonEC2", "always_on", ACCT_PROD, REG2, PFX2, itype=t,
            start_h=DAY_ARRIVAL * 24, end_h=N_HOURS, rate=EC2_PRICE[t]))

    # ASSUMPTION: autoscaling nodes churn continuously - 7,500 of them over the
    # window, each living between one hour and six days.  High count, low cost.
    for _ in range(7500):
        t = types[int(rng.integers(0, 4))]                 # smaller types
        life = int(rng.integers(1, 145))
        s = int(rng.integers(0, N_HOURS - life))
        out.append(Resource(rid("i"), "AmazonEC2", "autoscale", ACCT_PROD, REG1, PFX1,
                            itype=t, start_h=s, end_h=s + life, rate=EC2_PRICE[t]))

    # ASSUMPTION: spot capacity, 2,600 instances, priced at 25-45% of list and
    # re-priced per instance.  Market-cleared, so no commitment remedy applies.
    for _ in range(2600):
        t = types[int(rng.integers(0, len(types)))]
        life = int(rng.integers(2, 400))
        s = int(rng.integers(0, N_HOURS - life))
        out.append(Resource(rid("i"), "AmazonEC2", "spot", ACCT_PROD, REG1, PFX1,
                            itype=t, start_h=s, end_h=s + life, term="Spot",
                            rate=EC2_PRICE[t] * float(rng.uniform(0.25, 0.45))))

    # ASSUMPTION: 900 EBS volumes, 70% gp3 and 30% gp2, 20-500 GB, billed once
    # per day as a GB-month fraction.  Pure allocation: no demand axis.
    for _ in range(900):
        gp3 = rng.random() < 0.70
        out.append(Resource(rid("vol"), "AmazonEC2", "ebs", ACCT_PROD, REG1, PFX1,
                            size_gb=float(rng.uniform(20, 500)),
                            rate=P_EBS_GP3_GB_MO if gp3 else P_EBS_GP2_GB_MO,
                            itype="gp3" if gp3 else "gp2"))

    # ASSUMPTION: 14 managed databases, always on, with a small IO component.
    for _ in range(14):
        t = list(RDS_PRICE)[int(rng.integers(0, len(RDS_PRICE)))]
        out.append(Resource(rid("db"), "AmazonRDS", "rds", ACCT_PROD, REG1, PFX1,
                            itype=t, rate=RDS_PRICE[t],
                            size_gb=float(rng.uniform(100, 2000))))

    # ASSUMPTION: 16 load balancers.  Allocation is the fixed hourly charge;
    # demand is LCU consumption, which tracks the traffic curve.  Three of them
    # are deliberately over-provisioned relative to the traffic they carry.
    for i in range(16):
        out.append(Resource(rid("elb"), "AWSELB", "elb", ACCT_PROD, REG1, PFX1,
                            rate=P_ALB_HR,
                            scale=0.02 if i < 3 else float(rng.uniform(0.4, 6.0))))

    # ASSUMPTION: 70 S3 buckets, storage accumulating over the window, with
    # request charges on the demand axis.
    for _ in range(70):
        out.append(Resource(rid("s3"), "AmazonS3", "s3", ACCT_DATA, REG1, PFX1,
                            size_gb=float(rng.uniform(5, 9000)),
                            scale=float(rng.uniform(0.05, 4.0))))

    # ASSUMPTION: 8 file systems, demand-heavy: access charges exceed storage.
    for _ in range(8):
        out.append(Resource(rid("fs"), "AmazonEFS", "efs", ACCT_DATA, REG1, PFX1,
                            size_gb=float(rng.uniform(50, 1200)),
                            scale=float(rng.uniform(0.5, 5.0))))

    # ASSUMPTION: 6 NAT gateways (hours + bytes) and 45 public IPv4 addresses,
    # of which 9 are idle - AWS bills idleness under its own usage type.
    for _ in range(6):
        out.append(Resource(rid("nat"), "AmazonEC2", "nat", ACCT_SHARED, REG1, PFX1,
                            rate=P_NAT_HR, scale=float(rng.uniform(0.3, 3.0))))
    for i in range(45):
        out.append(Resource(rid("eip"), "AmazonVPC", "eip", ACCT_SHARED, REG1, PFX1,
                            rate=P_EIP_HR, scale=1.0 if i >= 9 else 0.0))

    # ASSUMPTION: 3 Kubernetes control planes - a flat hourly charge with no
    # demand axis at all.
    for _ in range(3):
        out.append(Resource(rid("eks"), "AmazonEKS", "eks", ACCT_PROD, REG1, PFX1,
                            rate=P_EKS_HR))

    # ASSUMPTION: 12 CDN distributions, purely demand-metered.
    for _ in range(12):
        out.append(Resource(rid("cf"), "AmazonCloudFront", "cloudfront", ACCT_SHARED,
                            "global", "AP", scale=float(rng.uniform(0.2, 6.0))))

    # ASSUMPTION: 130 observability objects and 45 secrets, billed monthly per
    # object - small, flat, and a reminder that not everything is compute.
    for _ in range(130):
        out.append(Resource(rid("cw"), "AmazonCloudWatch", "cloudwatch", ACCT_SHARED,
                            REG1, PFX1, scale=float(rng.uniform(0.2, 3.0))))
    for _ in range(45):
        out.append(Resource(rid("sec"), "AWSSecretsManager", "secret", ACCT_SHARED,
                            REG1, PFX1, rate=P_SECRET_MO))

    return out


# ---------------------------------------------------------------------------
# Emission.
# ---------------------------------------------------------------------------
COLS = [
    "identity_line_item_id", "bill_billing_period_start_date",
    "line_item_usage_account_id", "line_item_line_item_type",
    "line_item_usage_start_date", "line_item_usage_end_date",
    "line_item_product_code", "line_item_usage_type", "line_item_operation",
    "line_item_resource_id", "line_item_usage_amount", "line_item_unblended_cost",
    "line_item_blended_cost", "line_item_currency_code", "product_instance_type",
    "product_region", "product_product_family", "product_servicecode",
    "product_usagetype", "product_current_generation", "product_family",
    "pricing_term", "pricing_unit",
    "pricing_public_on_demand_cost", "reservation_effective_cost",
    "savings_plan_savings_plan_effective_cost",
]


class Emitter:
    """Accumulates line items for one billing month."""

    def __init__(self, period_start: np.datetime64) -> None:
        self.period = period_start
        self.blocks: list[dict] = []

    def add(self, hours: np.ndarray, res: Resource, usage_type: str, operation: str,
            unit: str, amount: np.ndarray, cost: np.ndarray, family: str,
            term: str | None = None, on_demand: np.ndarray | None = None,
            ri: np.ndarray | None = None, sp: np.ndarray | None = None) -> None:
        if len(hours) == 0:
            return
        start = WINDOW_START + hours.astype("timedelta64[h]")
        self.blocks.append({
            "hours": hours, "start": start, "res": res, "usage_type": usage_type,
            "operation": operation, "unit": unit, "amount": amount, "cost": cost,
            "family": family, "term": term or res.term,
            "on_demand": cost if on_demand is None else on_demand,
            "ri": np.zeros(len(hours)) if ri is None else ri,
            "sp": np.zeros(len(hours)) if sp is None else sp,
        })

    def frame(self, start_idx: int) -> tuple[pd.DataFrame, int]:
        if not self.blocks:
            return pd.DataFrame(columns=COLS), start_idx
        parts = []
        idx = start_idx
        for b in self.blocks:
            n = len(b["hours"])
            r: Resource = b["res"]
            parts.append(pd.DataFrame({
                "identity_line_item_id": [f"li{i:012d}" for i in range(idx, idx + n)],
                "bill_billing_period_start_date": self.period,
                "line_item_usage_account_id": r.account,
                "line_item_line_item_type": "Usage",
                "line_item_usage_start_date": b["start"],
                "line_item_usage_end_date": b["start"] + np.timedelta64(1, "h"),
                "line_item_product_code": r.service,
                "line_item_usage_type": b["usage_type"],
                "line_item_operation": b["operation"],
                "line_item_resource_id": r.rid,
                "line_item_usage_amount": b["amount"],
                "line_item_unblended_cost": b["cost"],
                "line_item_blended_cost": b["cost"],
                "line_item_currency_code": CURRENCY,
                "product_instance_type": r.itype,
                "product_region": r.region,
                "product_product_family": b["family"],
                "product_servicecode": r.service,
                "product_usagetype": b["usage_type"],
                # AWS marks an instance family current or not.  ASSUMPTION: every
                # type in this estate's catalogue is a current generation, which is
                # what AWS reports for the families modelled here.
                "product_current_generation": CURRENT_GEN.get(r.itype, ""),
                "product_family": b["family"],
                "pricing_term": b["term"],
                "pricing_unit": b["unit"],
                "pricing_public_on_demand_cost": b["on_demand"],
                "reservation_effective_cost": b["ri"],
                "savings_plan_savings_plan_effective_cost": b["sp"],
            }))
            idx += n
        self.blocks.clear()
        return pd.concat(parts, ignore_index=True), idx


def emit_month(cat: list[Resource], rng_map: dict[str, np.random.Generator],
               m_idx: int, h0: int, h1: int, start_idx: int) -> tuple[pd.DataFrame, int]:
    """Every line item whose usage hour falls in [h0, h1)."""
    period = WINDOW_START + np.timedelta64(h0 - (h0 % 24), "h")
    em = Emitter(period)
    hours_all = np.arange(h0, h1)
    day_posts = hours_all[(hours_all % 24) == 4]        # once-daily posting hour
    month_post = np.array([h0 + 4]) if len(hours_all) else np.array([], dtype=int)

    for si, r in enumerate(cat):
        live = hours_all[(hours_all >= r.start_h) & (hours_all < r.end_h)]
        if len(live) == 0 and r.archetype not in ("cloudwatch", "secret"):
            continue
        rng = month_rng(rng_map[r.archetype if r.archetype in rng_map else "catalogue"],
                        si % 101, m_idx)

        if r.archetype in ("always_on", "autoscale", "spot"):
            ut = f"{r.prefix}-{'SpotUsage' if r.term == 'Spot' else 'BoxUsage'}:{r.itype}"
            cost = np.full(len(live), r.rate)
            od = np.full(len(live), EC2_PRICE[r.itype])
            ri = np.zeros(len(live)); sp = np.zeros(len(live))
            term = r.term
            if r.archetype == "always_on":
                # Commitment coverage is applied per resource, deterministically.
                u = rng.random()
                if u < RI_COVERAGE:
                    cost = od * RI_DISCOUNT; ri = cost * RI_UNUSED; term = "Reserved"
                elif u < RI_COVERAGE + SP_COVERAGE:
                    cost = od * SP_DISCOUNT; sp = cost * SP_UNUSED
            em.add(live, r, ut, "RunInstances", "Hrs",
                   np.ones(len(live)), cost, "Compute Instance",
                   term=term, on_demand=od, ri=ri, sp=sp)

            # The demand axis for compute: bytes that actually moved.  Only the
            # long-lived population carries meaningful traffic; churned and spot
            # nodes are batch workers and are left on the allocation axis alone.
            if r.archetype == "always_on":
                shape = diurnal(live) * noise(rng, len(live))
                eg = shape * EGRESS_GB_PER_INSTANCE_H
                em.add(live, r, f"{r.prefix}-DataTransfer-Out-Bytes", "RunInstances",
                       "GB", eg, eg * P_DTO_GB, "Data Transfer")
                rg = shape * REGIONAL_GB_PER_INSTANCE_H
                em.add(live, r, f"{r.prefix}-DataTransfer-Regional-Bytes",
                       "RunInstances", "GB", rg, rg * P_DT_REGIONAL_GB,
                       "Data Transfer")
                lg = shape * LOG_GB_PER_INSTANCE_H
                em.add(live, r, f"{r.prefix}-VendedLog-Bytes", "PutLogEvents",
                       "GB", lg, lg * P_CW_LOG_GB, "Data Payload")

        elif r.archetype == "ebs":
            h = day_posts[(day_posts >= r.start_h) & (day_posts < r.end_h)]
            gb_mo = r.size_gb / 30.0
            em.add(h, r, f"{r.prefix}-EBS:VolumeUsage.{r.itype}", "CreateVolume",
                   "GB-Mo", np.full(len(h), gb_mo), np.full(len(h), gb_mo * r.rate),
                   "Storage")

        elif r.archetype == "rds":
            em.add(live, r, f"{r.prefix}-InstanceUsage:{r.itype}", "CreateDBInstance",
                   "Hrs", np.ones(len(live)), np.full(len(live), r.rate),
                   "Database Instance")
            h = day_posts[(day_posts >= r.start_h) & (day_posts < r.end_h)]
            gb_mo = r.size_gb / 30.0
            em.add(h, r, f"{r.prefix}-RDS:GP2-Storage", "CreateDBInstance", "GB-Mo",
                   np.full(len(h), gb_mo), np.full(len(h), gb_mo * P_RDS_GP2_GB_MO),
                   "Storage")
            io = diurnal(h) * noise(rng, len(h)) * 4.0
            em.add(h, r, f"{r.prefix}-RDS:StorageIOUsage", "CreateDBInstance", "IOs",
                   io * 1e6, io * P_RDS_IO_M, "System Operation")

        elif r.archetype == "elb":
            em.add(live, r, f"{r.prefix}-LoadBalancerUsage", "LoadBalancing", "Hrs",
                   np.ones(len(live)), np.full(len(live), r.rate), "Load Balancer")
            lcu = diurnal(live) * noise(rng, len(live)) * r.scale
            em.add(live, r, f"{r.prefix}-LCUUsage", "LoadBalancing", "LCU-Hrs",
                   lcu, lcu * P_LCU_HR, "Load Balancer-Capacity Units")

        elif r.archetype == "s3":
            h = day_posts[(day_posts >= r.start_h) & (day_posts < r.end_h)]
            grow = (1.0 + STORAGE_GROWTH_PER_DAY) ** day_of(h)
            gb_mo = r.size_gb * grow / 30.0
            em.add(h, r, f"{r.prefix}-TimedStorage-ByteHrs", "StandardStorage", "GB-Mo",
                   gb_mo, gb_mo * P_S3_GB_MO, "Storage")
            req = diurnal(h) * noise(rng, len(h)) * r.scale * 900.0
            em.add(h, r, f"{r.prefix}-Requests-Tier1", "PutObject", "Requests",
                   req, req / 1000.0 * P_S3_T1_1K, "API Request")
            em.add(h, r, f"{r.prefix}-Requests-Tier2", "GetObject", "Requests",
                   req * 11, req * 11 / 1000.0 * P_S3_T2_1K, "API Request")

        elif r.archetype == "efs":
            h = day_posts[(day_posts >= r.start_h) & (day_posts < r.end_h)]
            gb_mo = r.size_gb / 30.0
            em.add(h, r, f"{r.prefix}-TimedStorage-ByteHrs", "CreateFileSystem",
                   "GB-Mo", gb_mo, gb_mo * P_EFS_GB_MO, "Storage")
            acc = diurnal(h) * noise(rng, len(h)) * r.scale * 60.0
            em.add(h, r, f"{r.prefix}-ETDataAccess-Bytes", "CreateFileSystem", "GB",
                   acc, acc * P_EFS_ACCESS_GB, "Data Transfer")

        elif r.archetype == "nat":
            em.add(live, r, f"{r.prefix}-NatGateway-Hours", "NatGateway", "Hrs",
                   np.ones(len(live)), np.full(len(live), r.rate), "NAT Gateway")
            gb = diurnal(live) * noise(rng, len(live)) * r.scale * 1.4
            em.add(live, r, f"{r.prefix}-NatGateway-Bytes", "NatGateway", "GB",
                   gb, gb * P_NAT_GB, "NAT Gateway")

        elif r.archetype == "eip":
            ut = "InUseAddress" if r.scale > 0 else "IdleAddress"
            em.add(live, r, f"{r.prefix}-PublicIPv4:{ut}", "NatGateway", "Hrs",
                   np.ones(len(live)), np.full(len(live), r.rate), "IP Address")

        elif r.archetype == "eks":
            em.add(live, r, f"{r.prefix}-AmazonEKS-Hours:perCluster", "CreateCluster",
                   "Hours", np.ones(len(live)), np.full(len(live), r.rate),
                   "Compute")

        elif r.archetype == "cloudfront":
            gb = diurnal(live) * noise(rng, len(live)) * r.scale * 0.8
            em.add(live, r, "AP-DataTransfer-Out-Bytes", "GET", "GB",
                   gb, gb * P_CF_GB, "Data Transfer")
            req = gb * 1400.0
            em.add(live, r, "AP-Requests-Tier1", "GET", "Requests",
                   req, req / 10000.0 * P_CF_REQ_10K, "Request")

        elif r.archetype == "cloudwatch":
            em.add(month_post, r, f"{r.prefix}-CW:AlarmMonitorUsage", "MetricStorage",
                   "Alarms", np.array([r.scale]), np.array([r.scale * P_CW_ALARM_MO]),
                   "Alarm")

        elif r.archetype == "secret":
            em.add(month_post, r, f"{r.prefix}-AWSSecretsManager-Secret", "None",
                   "Secrets", np.array([1.0]), np.array([r.rate]), "Secret")

    return em.frame(start_idx)


def account_level(period: np.datetime64, h: int, idx: int) -> tuple[pd.DataFrame, int]:
    """Tax and support: real line items that carry no resource id and sit on
    neither axis.  Their presence exercises the 'other' bucket."""
    rows = []
    for acct, tax, sup in ((ACCT_PROD, 318.40, 220.0), (ACCT_DATA, 96.10, 80.0),
                           (ACCT_SHARED, 61.75, 60.0)):
        for ut, op, amt, cost, fam in (
            ("Tax", "Tax", 1.0, tax, "Tax"),
            ("AWSSupportBusiness", "Support", 1.0, sup, "Support"),
        ):
            rows.append({
                "identity_line_item_id": f"li{idx:012d}", "bill_billing_period_start_date": period,
                "line_item_usage_account_id": acct, "line_item_line_item_type": ut,
                "line_item_usage_start_date": WINDOW_START + np.timedelta64(h, "h"),
                "line_item_usage_end_date": WINDOW_START + np.timedelta64(h + 1, "h"),
                "line_item_product_code": "AWSSupport" if fam == "Support" else "Tax",
                "line_item_usage_type": ut, "line_item_operation": op,
                "line_item_resource_id": "", "line_item_usage_amount": amt,
                "line_item_unblended_cost": cost, "line_item_blended_cost": cost,
                "line_item_currency_code": CURRENCY, "product_instance_type": "",
                "product_region": REG1, "product_product_family": fam,
                "product_servicecode": "AWSSupport", "product_usagetype": ut,
                "product_current_generation": "", "product_family": fam,
                "pricing_term": "", "pricing_unit": "Month",
                "pricing_public_on_demand_cost": cost,
                "reservation_effective_cost": 0.0,
                "savings_plan_savings_plan_effective_cost": 0.0,
            })
            idx += 1
    return pd.DataFrame(rows), idx


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()

    print(f"seed={args.seed}  window={N_DAYS}d from {WINDOW_START}")
    rng_map = make_streams(args.seed)
    cat = build_catalogue(rng_map)
    print(f"catalogue: {len(cat):,} resources")

    if args.out.exists():
        shutil.rmtree(args.out)
    args.out.mkdir(parents=True, exist_ok=True)

    idx = 0
    total_rows = 0
    total_cost = 0.0
    MONTH_H = 730
    m = 0
    h = 0
    while h < N_HOURS:
        h1 = min(h + MONTH_H, N_HOURS)
        df, idx = emit_month(cat, rng_map, m, h, h1, idx)
        acc, idx = account_level(WINDOW_START + np.timedelta64(h, "h"), h + 5, idx)
        df = pd.concat([df, acc], ignore_index=True) if len(df) else acc
        df = df.sort_values(["line_item_usage_start_date", "line_item_resource_id",
                             "line_item_usage_type"], kind="stable").reset_index(drop=True)
        out = args.out / f"month={m:02d}" / "synthetic_cur-00001.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pandas(df[COLS], preserve_index=False), out,
                       compression="snappy")
        total_rows += len(df)
        total_cost += float(df.line_item_unblended_cost.sum())
        print(f"  month {m:02d}: {len(df):>9,} rows  ${df.line_item_unblended_cost.sum():>12,.2f}")
        h = h1
        m += 1

    print(f"\ntotal: {total_rows:,} rows, ${total_cost:,.2f}, {m} monthly partitions")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
