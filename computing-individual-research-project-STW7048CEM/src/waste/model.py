"""Phase 5 - the waste model.

The question this module exists to answer is narrow and unflattering: does a
machine-learning model add anything at all over the deterministic rules engine
in ``src.waste.rules``?

The honest prior is that it does not, and the result reported here is that it
does not.  The labels are produced by the rules engine, so a model that scores
well on them has, at best, learned the rules.  Three things are therefore done
before any model is fitted:

  1.  The class balance is reported exactly, including the fact that 98% of the
      positive class is a single rule (R3, gp2 -> gp3 EBS migration) applied to
      23,130 near-zero-cost ephemeral volumes.
  2.  Every candidate feature is audited against every rule that contributes a
      label, by asking whether a depth-1 stump on that feature, or a depth-2
      tree on (service, feature), can reconstruct the rule's own positive set.
      Features that reconstruct a rule are dropped, and the dropped list with
      its reconstruction scores is written into the evaluation output.
  3.  Features that would reconstruct a rule by construction are never built at
      all, and the list of those is written down in NEVER_BUILT below.

Evaluation is a temporal split on resource first_hour: resources that first
appeared earlier train, resources that first appeared later test.  Every
headline figure is dollar-weighted, because 606 persistent resources carry
73.5% of the bill while 34,611 sub-day resources carry 4.5%, so an unweighted
accuracy on this estate is a statement about ephemeral EBS volumes and nothing
else.

Run:  python -m src.waste.model
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from src.config import DB_PATH as _DB_PATH

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DB_PATH = _DB_PATH
LEDGER = ROOT / "reports" / "waste_ledger.csv"
SUMMARY = ROOT / "reports" / "waste_summary.csv"
EVAL_OUT = ROOT / "reports" / "waste_model_eval.csv"
ABLATION_OUT = ROOT / "reports" / "ablation.csv"

RANDOM_SEED = 20260920

# A resource is positive if the deterministic audit flagged it under a rule
# whose finding is arithmetic on the bill ('certain') or on a published dated
# AWS rate ('high').  'inferred' rules are behavioural signatures - flatness,
# a zero demand axis, a frozen snapshot size - which is exactly what the model
# features are, so using them as labels would be circular by construction.
POSITIVE_CONFIDENCES = ("certain", "high")

# Compute Optimizer findings do not exist for this account.  The probe was run
# against the wrong region and was never resolved, so no external utilisation
# label is available and nothing here depends on one.
COMPUTE_OPTIMIZER_AVAILABLE = False

# Features deliberately never constructed, because each one is the rule's own
# test expressed as a column.  Building them and then dropping them in the
# audit would be theatre; they are listed so the omission is on the record.
NEVER_BUILT = {
    "idle_cost / idle_share": (
        "R2 is 'AWS billed this line as PublicIPv4:IdleAddress'. The idle axis "
        "of the two-axis taxonomy is fed by that same usage type, so "
        "idle_cost > 0 selects exactly the 451 R2 resources and nothing else "
        "(451/451, F1 = 1.000). Verified before exclusion."
    ),
    "usage_type / volume_type / storage class tokens": (
        "R3 is 'line_item_usage_type LIKE %EBS:VolumeUsage.gp2%' and R2 is a "
        "usage-type match. Any usage-type-derived column reconstructs both "
        "rules exactly."
    ),
    "effective hourly rate (cost / usage_amount)": (
        "R1 and R4 both gate on abs(billed_rate - published_on_demand_rate) "
        "<= 0.002. The effective rate is literally the left-hand side of the "
        "rule's own test."
    ),
    "product_current_generation, price-list joins, pricing_term": (
        "R1 and R4 select on-demand hours whose usage_type is a key in the "
        "rule's published rate table. These columns are the join key."
    ),
    "recoverable_* or anything else read from the ledger": (
        "The ledger is the label. Any ledger column other than the label "
        "itself is the label with extra steps."
    ),
}

# Prior direction of the monotonic constraints, stated before fitting so that
# the SHAP check in section 6 is a test and not a description.
#
#   flatness  = 1 / (1 + cost_cv).  The FinOps prior is that a resource whose
#             cost never moves is not responding to demand, so higher flatness
#             should raise the waste score: +1.
#   cost_cv   is a strictly decreasing function of flatness, so it carries -1.
#             Without this the flatness constraint is vacuous: the model would
#             simply route the same information through the unconstrained twin.
#   duty_cycle = billed_hours / wall_hours.  The prior is that an always-on
#             resource is the one worth committing or eliminating: +1.
MONOTONE = {"flatness": 1, "cost_cv": -1, "duty_cycle": 1}

TWO_AXIS_BLOCK = ["demand_share", "log_alloc_demand", "pure_allocation"]

PROFILE_NUMERIC = [
    "duty_cycle", "cost_cv", "flatness", "demand_share", "log_alloc_demand",
    "billed_hours", "wall_hours", "cost",
]
PROFILE_BOOL = ["pure_allocation"]
PROFILE_CAT = ["service", "lifecycle_class", "region", "instance_type"]

DERIVED_NUMERIC = [
    "hod_peak_trough", "hod_entropy", "hod_top_share", "n_distinct_hod",
    "weekend_weekday_ratio", "weekend_share",
    "trend_rel_per_30d", "trend_r2",
    "n_gaps", "max_gap_hours", "gap_fraction", "span_hours",
    "hourly_cost_skew", "zero_hour_share",
]

TOP_K = (10, 50, 100, 500)


# ---------------------------------------------------------------------------
# 1.  Labels
# ---------------------------------------------------------------------------

# R2 is excluded from the PRIMARY label set, and the exclusion is a result, not
# a convenience.  R2 is "AWS billed this line as PublicIPv4:IdleAddress": the
# provider has already published the answer, so no model can earn credit for
# predicting it.  Worse, within AmazonVPC the two-axis block reconstructs R2
# exactly - an idle address carries alloc_cost = 0 and demand_cost = 0, so
# pure_allocation is False for all 451 R2 resources and True for all 740 other
# VPC resources (1191/1191, F1 = 1.000), and demand_share is NULL on precisely
# the same partition.  The two-axis block is the object of the H4 ablation, so
# leaving R2 in the labels would make that ablation measure the leak rather
# than the hypothesis.  Both label sets are fitted and both are reported.
PRIMARY_EXCLUDED_RULES = ("R2",)

LABEL_SETS = {
    "certain_high_all": (),
    "certain_high_ex_R2": PRIMARY_EXCLUDED_RULES,
}
PRIMARY_LABEL_SET = "certain_high_ex_R2"


def load_labels(exclude_rules: tuple = ()) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Positive = flagged by at least one certain- or high-confidence rule."""
    led = pd.read_csv(LEDGER)
    keep = led[led["confidence"].isin(POSITIVE_CONFIDENCES)
               & ~led["rule_id"].isin(exclude_rules)]
    per_rule = (
        keep.groupby(["rule_id", "rule", "confidence"], as_index=False)
        .agg(n_resources=("resource_id", "nunique"),
             observed_cost_usd=("observed_cost_usd", "sum"),
             recoverable_observed_usd=("recoverable_observed_usd", "sum"))
        .sort_values("n_resources", ascending=False)
    )
    labels = (
        keep.groupby("resource_id", as_index=False)
        .agg(n_rules=("rule_id", "nunique"),
             rules=("rule_id", lambda s: "|".join(sorted(set(s)))),
             recoverable_usd=("recoverable_observed_usd", "sum"))
    )
    labels["y"] = 1
    return labels, per_rule


def rule_positive_sets(exclude_rules: tuple = ()) -> dict[str, set]:
    """resource sets per contributing rule, for the leakage audit."""
    led = pd.read_csv(LEDGER)
    keep = led[led["confidence"].isin(POSITIVE_CONFIDENCES)
               & ~led["rule_id"].isin(exclude_rules)]
    out = {r: set(g["resource_id"]) for r, g in keep.groupby("rule_id")}
    out["ANY"] = set(keep["resource_id"])
    return out


# ---------------------------------------------------------------------------
# 2.  Features
# ---------------------------------------------------------------------------

_DERIVED_SQL_HOD = """
SELECT resource_id, extract(hour FROM hour) AS hod, sum(cost) AS c, count(*) AS n
FROM resource_hours GROUP BY 1, 2
"""

_DERIVED_SQL_DOW = """
SELECT resource_id,
       CASE WHEN extract(dow FROM hour) IN (0, 6) THEN 1 ELSE 0 END AS wknd,
       sum(cost) AS c, count(*) AS n
FROM resource_hours GROUP BY 1, 2
"""

_DERIVED_SQL_SHAPE = """
SELECT resource_id,
       count(*)                                          AS n_billed_hours,
       (epoch(max(hour)) - epoch(min(hour))) / 3600.0 + 1 AS span_hours,
       regr_slope(cost, epoch(hour) / 3600.0)            AS slope_per_hour,
       regr_r2(cost, epoch(hour) / 3600.0)               AS trend_r2,
       avg(cost)                                         AS mean_c,
       stddev_samp(cost)                                 AS sd_c,
       sum(CASE WHEN cost <= 0 THEN 1 ELSE 0 END)        AS n_zero_hours
FROM resource_hours GROUP BY 1
"""

_DERIVED_SQL_SKEW = """
SELECT resource_id, skewness(cost) AS hourly_cost_skew
FROM resource_hours GROUP BY 1
"""

_DERIVED_SQL_GAPS = """
SELECT resource_id,
       sum(CASE WHEN d > 1.5 THEN 1 ELSE 0 END) AS n_gaps,
       coalesce(max(d) - 1.0, 0.0)              AS max_gap_hours
FROM (
    SELECT resource_id,
           (epoch(hour) - epoch(lag(hour) OVER (PARTITION BY resource_id
                                                ORDER BY hour))) / 3600.0 AS d
    FROM resource_hours
) GROUP BY 1
"""


def _hod_features(con) -> pd.DataFrame:
    d = con.execute(_DERIVED_SQL_HOD).fetchdf()
    d["c"] = d["c"].clip(lower=0.0)
    tot = d.groupby("resource_id")["c"].transform("sum")
    d["p"] = np.where(tot > 0, d["c"] / tot, 0.0)
    g = d.groupby("resource_id")
    ent = g["p"].apply(lambda p: float(-(p[p > 0] * np.log(p[p > 0])).sum()))
    out = pd.DataFrame({
        "hod_entropy": ent / np.log(24.0),
        "hod_top_share": g["p"].max(),
        "n_distinct_hod": g.size(),
    })
    # peak/trough on the hours that are actually present, mean cost per hour
    d["cph"] = d["c"] / d["n"].clip(lower=1)
    pk = g.apply(lambda x: float(x["cph"].max() / x["cph"][x["cph"] > 0].min())
                 if (x["cph"] > 0).any() else np.nan)
    out["hod_peak_trough"] = pk
    return out.reset_index()


def _dow_features(con) -> pd.DataFrame:
    d = con.execute(_DERIVED_SQL_DOW).fetchdf()
    p = d.pivot_table(index="resource_id", columns="wknd",
                      values=["c", "n"], aggfunc="sum", fill_value=0.0)
    for k in (0, 1):
        for v in ("c", "n"):
            if (v, k) not in p.columns:
                p[(v, k)] = 0.0
    wk_rate = p[("c", 0)] / p[("n", 0)].replace(0, np.nan)
    we_rate = p[("c", 1)] / p[("n", 1)].replace(0, np.nan)
    out = pd.DataFrame({
        "weekend_weekday_ratio": we_rate / wk_rate.replace(0, np.nan),
        "weekend_share": p[("c", 1)] / (p[("c", 0)] + p[("c", 1)]).replace(0, np.nan),
    })
    return out.reset_index()


def _shape_features(con) -> pd.DataFrame:
    d = con.execute(_DERIVED_SQL_SHAPE).fetchdf()
    sk = con.execute(_DERIVED_SQL_SKEW).fetchdf()
    gp = con.execute(_DERIVED_SQL_GAPS).fetchdf()
    d = d.merge(sk, on="resource_id", how="left").merge(gp, on="resource_id", how="left")
    # a slope in dollars/hour means nothing across four orders of magnitude of
    # resource size, so it is normalised by the resource's own mean hourly cost
    # and expressed over a 30-day window.
    d["trend_rel_per_30d"] = np.where(
        d["mean_c"] > 0, d["slope_per_hour"] / d["mean_c"] * 720.0, 0.0)
    d["gap_fraction"] = 1.0 - d["n_billed_hours"] / d["span_hours"].clip(lower=1.0)
    d["zero_hour_share"] = d["n_zero_hours"] / d["n_billed_hours"].clip(lower=1)
    d["n_gaps"] = d["n_gaps"].fillna(0.0)
    d["max_gap_hours"] = d["max_gap_hours"].fillna(0.0)
    return d[["resource_id", "span_hours", "trend_rel_per_30d", "trend_r2",
              "hourly_cost_skew", "n_gaps", "max_gap_hours", "gap_fraction",
              "zero_hour_share"]]


def build_features(con) -> pd.DataFrame:
    prof = con.execute("SELECT * FROM resource_profile").fetchdf()
    prof["first_hour"] = pd.to_datetime(prof["first_hour"], utc=True)
    prof["last_hour"] = pd.to_datetime(prof["last_hour"], utc=True)
    for part in (_hod_features(con), _dow_features(con), _shape_features(con)):
        prof = prof.merge(part, on="resource_id", how="left")
    prof["instance_type"] = prof["instance_type"].replace("", np.nan)
    prof["pure_allocation"] = prof["pure_allocation"].astype(float)
    # log_alloc_demand is NULL wherever demand_cost is zero, which is 20.8% of
    # attributed cost.  A NULL there is information, not absence, so it gets an
    # explicit indicator rather than an imputed value.
    prof["log_alloc_demand_missing"] = prof["log_alloc_demand"].isna().astype(float)
    return prof


def attach_labels(prof: pd.DataFrame, exclude_rules: tuple = ()) -> pd.DataFrame:
    labels, _ = load_labels(exclude_rules)
    out = prof.drop(columns=[c for c in ("y", "rules", "recoverable_usd")
                             if c in prof.columns]).merge(
        labels[["resource_id", "y", "rules", "recoverable_usd"]],
        on="resource_id", how="left")
    out["y"] = out["y"].fillna(0).astype(int)
    out["rules"] = out["rules"].fillna("")
    out["recoverable_usd"] = out["recoverable_usd"].fillna(0.0)
    return out


def feature_columns(df: pd.DataFrame, dropped: set[str]) -> tuple[list[str], list[str]]:
    num = [c for c in PROFILE_NUMERIC + PROFILE_BOOL + DERIVED_NUMERIC
           + ["log_alloc_demand_missing"]
           if c in df.columns and c not in dropped]
    cat = [c for c in PROFILE_CAT if c in df.columns and c not in dropped]
    return num, cat


# ---------------------------------------------------------------------------
# 3.  Leakage audit
#
# The labels are the output of rules that are themselves functions of billing
# shape.  The question for each feature is therefore not "is it correlated with
# the label" - everything is - but "does it reconstruct a particular rule's own
# selection test".  The operationalisation:
#
#   depth-1  : best single threshold on the feature alone, over all resources.
#   depth-2  : a depth-2 CART on (service, feature), which is exactly the
#              interaction a gradient-boosted tree finds in its first two
#              splits.  service is itself a mandated feature, so conditioning
#              on it is not a handicap the model would decline to take.
#
# Score is F1 against the rule's own positive set.  A feature that reaches
# F1 >= RECONSTRUCTION_F1 for any rule is not measuring waste, it is measuring
# the rule, and it is dropped.
# ---------------------------------------------------------------------------

RECONSTRUCTION_F1 = 0.95

# A reconstruction test needs enough positives that isolating them is not
# memorisation.  A depth-2 tree can put a box around 4 points using any
# continuous feature at all and score F1 = 1.000 in sample, which says nothing.
# Rules below this size are handled structurally instead: the rule's source in
# src/waste/rules.py is read and its gate columns are named directly.
MIN_RULE_POSITIVES = 50

# ---------------------------------------------------------------------------
# The audit has to separate two things that a single F1 number confuses.
#
#   LEAKAGE     the feature is the rule's own test, or a deterministic function
#               of it.  The model given this feature learns the rule.  Drop.
#
#   CONFOUNDING the feature predicts the rule well because the rule targets a
#               homogeneous class of resource, not because the rule consults
#               the feature.  pure_allocation reaches cross-fitted F1 = 0.967
#               against R3 - not because R3 looks at the demand axis, it does
#               not, but because R3 targets EBS volumes and the CUR emits no
#               demand-side usage type for an EBS volume at all, so every
#               volume is pure-allocation by construction.  src/waste/rules.py
#               says exactly this in _demand_capable_pairs.
#
# Confounding is not fixed by dropping the feature; dropping on confounding
# alone would delete the entire feature set here and leave nothing to ablate.
# Confounding IS the finding, and it is reported rather than patched.  So a
# feature is dropped only when BOTH hold: the rule's source consults it (or a
# deterministic function of it), AND it reconstructs that rule.
#
# What each labelling rule actually gates on, read from src/waste/rules.py:
#
#   R1a/R1b/R1c  usage_type in a published rate table, lifecycle_class in
#                ('e_halfyear','f_persistent'), duty_cycle >= 0.95,
#                pricing_term = 'OnDemand', billed rate == list rate
#   R2           usage_type LIKE '%IdleAddress%'
#   R3           usage_type LIKE '%EBS:VolumeUsage.gp2%'
#   R4           usage_type in EC2_MODERNISATION, billed rate == list rate
#   R7a          usage_type, and an observed capacity-mode switch
#
# usage_type is not a profile column, so it maps onto the feature set through
# instance_type (the rate tables are keyed on instance type plus a region
# prefix) and, for R2 only, through the two-axis block: an idle address is
# billed entirely on the marker_idle axis, so alloc_cost = demand_cost = 0,
# which makes pure_allocation False and demand_share NULL on exactly the R2
# partition and nowhere else in AmazonVPC.
# ---------------------------------------------------------------------------

AXIS_DERIVED = ("demand_share", "log_alloc_demand", "pure_allocation",
                "log_alloc_demand_missing")

RULE_GATE_FEATURES = {
    "R1a": ("instance_type", "lifecycle_class", "duty_cycle"),
    "R1b": ("instance_type", "lifecycle_class", "duty_cycle"),
    "R1c": ("instance_type", "lifecycle_class", "duty_cycle"),
    "R2": AXIS_DERIVED,
    "R3": (),
    "R4": ("instance_type",),
    "R7a": (),
}

# Dropped on the rule source alone, because the rules that consult them carry
# 30 resources between them - far too few for a reconstruction statistic to
# mean anything, so the decision is made by reading the code.
STRUCTURAL_DROPS = {
    "instance_type": (
        "join key, not a behaviour. R1a/R1b/R1c and R4 select rows whose "
        "usage_type is a key in the rule's own published rate table "
        "(EC2_COMPUTE_SP_1YR_NO_UPFRONT, RDS_RI_1YR_NO_UPFRONT, "
        "ELASTICACHE_RN_1YR_NO_UPFRONT, EC2_MODERNISATION in "
        "src/waste/rules.py). usage_type is instance_type with a region "
        "prefix, so a model given instance_type memorises a six-row rate "
        "table. Those four rules hold 30 resources between them, below the "
        "n >= 50 needed for the statistical test, so the drop is made from "
        "the rule source."
    ),
}

# lifecycle_class and duty_cycle are also R1 gate features, and R1's gate is
# written in src/waste/rules.py as
# lifecycle_class in COMMITMENT_LIFECYCLES and duty_cycle >= 0.95.  They are
# NOT dropped: the brief fixes the feature list, two monotonic constraints are
# declared on duty_cycle and flatness, and R1 is 17 of 23,604 positives.  They
# are flagged instead, and a leak-controlled variant without them is fitted so
# the reader can see what they were worth.
LEAK_FLAGGED = ("duty_cycle", "lifecycle_class")
LEAK_FLAGGED_NOTE = (
    "R1's eligibility gate in src/waste/rules.py is literally "
    "lifecycle_class in ('e_halfyear','f_persistent') AND duty_cycle >= 0.95"
)


def _cv_f1(x: np.ndarray, y: np.ndarray, max_depth: int) -> float:
    """Cross-fitted F1: fit on one half, score on the other, both ways.

    In-sample F1 rewards memorising a handful of positives. Cross-fitting does
    not, so what survives is a reconstruction that generalises, which is what
    leakage actually means.
    """
    from sklearn.metrics import f1_score
    from sklearn.model_selection import StratifiedKFold
    from sklearn.tree import DecisionTreeClassifier
    if y.sum() < 2 or y.sum() == len(y):
        return 0.0
    pred = np.zeros(len(y), dtype=int)
    skf = StratifiedKFold(n_splits=2, shuffle=True, random_state=RANDOM_SEED)
    for tr_i, te_i in skf.split(x, y):
        t = DecisionTreeClassifier(max_depth=max_depth, random_state=RANDOM_SEED,
                                   class_weight="balanced", min_samples_leaf=20)
        t.fit(x[tr_i], y[tr_i])
        pred[te_i] = t.predict(x[te_i])
    return float(f1_score(y, pred))


def leakage_audit(df: pd.DataFrame, exclude_rules: tuple = ()
                  ) -> tuple[pd.DataFrame, dict, dict, pd.DataFrame]:
    """Score every candidate feature against every contributing rule."""
    sets = rule_positive_sets(exclude_rules)
    svc = pd.factorize(df["service"])[0].reshape(-1, 1).astype(float)
    cands = [c for c in PROFILE_NUMERIC + PROFILE_BOOL + PROFILE_CAT
             + DERIVED_NUMERIC if c in df.columns]
    rows = []
    for feat in cands:
        col = df[feat]
        if col.dtype == object or str(col.dtype) == "category":
            v = pd.factorize(col.astype(str))[0].astype(float)
        else:
            v = pd.to_numeric(col, errors="coerce").astype(float).to_numpy()
        v = np.nan_to_num(v, nan=-1e12, posinf=1e12, neginf=-1e12).reshape(-1, 1)
        both = np.hstack([svc, v])
        for rule, members in sets.items():
            y = df["resource_id"].isin(members).to_numpy().astype(int)
            npos = int(y.sum())
            testable = npos >= MIN_RULE_POSITIVES
            rows.append({
                "feature": feat, "rule_id": rule, "n_rule_positives": npos,
                "testable": testable,
                "f1_depth1_feature_alone": round(_cv_f1(v, y, 1), 4) if testable else np.nan,
                "f1_depth2_service_x_feature": round(_cv_f1(both, y, 2), 4) if testable else np.nan,
            })
    audit = pd.DataFrame(rows)
    audit["max_f1"] = audit[["f1_depth1_feature_alone",
                             "f1_depth2_service_x_feature"]].max(axis=1)
    live = audit[(audit.rule_id != "ANY") & audit.testable].copy()
    worst = (live.sort_values("max_f1", ascending=False)
             .groupby("feature", as_index=False).first())
    # classify every (feature, rule) pair: does the rule's source consult it?
    audit["rule_consults_feature"] = [
        f in RULE_GATE_FEATURES.get(r, ()) for f, r in
        zip(audit["feature"], audit["rule_id"])]
    audit["verdict"] = np.where(
        audit["max_f1"] < RECONSTRUCTION_F1, "below threshold",
        np.where(audit["rule_consults_feature"], "LEAKAGE", "confounding"))
    live["rule_consults_feature"] = [
        f in RULE_GATE_FEATURES.get(r, ()) for f, r in
        zip(live["feature"], live["rule_id"])]

    dropped = dict(STRUCTURAL_DROPS)
    leaky = live[(live.max_f1 >= RECONSTRUCTION_F1) & live.rule_consults_feature]
    for rec in leaky.sort_values("max_f1", ascending=False).itertuples():
        if rec.feature in dropped:
            continue
        dropped[rec.feature] = (
            f"LEAKAGE: {rec.rule_id}'s source consults it and it reconstructs "
            f"{rec.rule_id} at cross-fitted F1={rec.max_f1:.3f} "
            f"(depth1={rec.f1_depth1_feature_alone:.3f}, depth2 "
            f"service x feature={rec.f1_depth2_service_x_feature:.3f}) over "
            f"{rec.n_rule_positives} rule positives"
        )
    confounded = (live[(live.max_f1 >= RECONSTRUCTION_F1)
                       & ~live.rule_consults_feature]
                  .sort_values("max_f1", ascending=False)
                  .groupby("feature", as_index=False).first())
    flagged = {}
    for f in LEAK_FLAGGED:
        if f in df.columns and f not in dropped:
            r = worst[worst.feature == f]
            score = float(r["max_f1"].iloc[0]) if len(r) else float("nan")
            rule = r["rule_id"].iloc[0] if len(r) else "?"
            flagged[f] = (f"kept (the brief fixes the feature list and declares "
                          f"a monotonic constraint on duty_cycle) but flagged: "
                          f"{LEAK_FLAGGED_NOTE}. Best cross-fitted "
                          f"reconstruction {rule} F1={score:.3f}.")
    return audit, dropped, flagged, confounded


# ---------------------------------------------------------------------------
# 4.  Temporal split and metrics
# ---------------------------------------------------------------------------

SPLIT_QUANTILE = 0.70


def temporal_split(df: pd.DataFrame, q: float = SPLIT_QUANTILE):
    """Train on resources that first appeared earlier; test on later ones.

    Never a random k-fold: a resource's first_hour is time-ordered and the
    estate churns, so a random split would train on the same week it tests on.
    """
    cut = df["first_hour"].quantile(q)
    tr = df[df["first_hour"] < cut].copy()
    te = df[df["first_hour"] >= cut].copy()
    return tr, te, cut


def dollar_metrics(y: np.ndarray, score: np.ndarray, cost: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    order = np.argsort(-score, kind="stable")
    y_s, c_s = y[order], cost[order]
    pos_cost = float(cost[y == 1].sum())
    out = {
        "n_test": int(len(y)),
        "n_pos": int(y.sum()),
        "pos_rate": round(float(y.mean()), 6),
        "test_cost_usd": round(float(cost.sum()), 2),
        "pos_cost_usd": round(pos_cost, 2),
        "pr_auc": round(float(average_precision_score(y, score)), 4)
        if 0 < y.sum() < len(y) else np.nan,
        "roc_auc": round(float(roc_auc_score(y, score)), 4)
        if 0 < y.sum() < len(y) else np.nan,
    }
    for k in TOP_K:
        kk = min(k, len(y))
        yk, ck = y_s[:kk], c_s[:kk]
        out[f"precision_at_{k}"] = round(float(yk.mean()), 4)
        out[f"dw_precision_at_{k}"] = round(
            float((ck * yk).sum() / ck.sum()) if ck.sum() > 0 else 0.0, 4)
        out[f"dw_recall_at_{k}"] = round(
            float((ck * yk).sum() / pos_cost) if pos_cost > 0 else 0.0, 4)
        out[f"n_true_pos_at_{k}"] = int(yk.sum())
        out[f"caught_usd_at_{k}"] = round(float((ck * yk).sum()), 2)
    # recall at the model's own operating point, thresholded at the base rate
    thr = np.quantile(score, 1.0 - y.mean()) if 0 < y.mean() < 1 else 0.5
    pred = (score >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum())
    out["recall_at_base_rate"] = round(tp / max(int(y.sum()), 1), 4)
    out["precision_at_base_rate"] = round(tp / max(int(pred.sum()), 1), 4)
    out["dw_recall_at_base_rate"] = round(
        float(cost[(pred == 1) & (y == 1)].sum()) / pos_cost if pos_cost > 0 else 0.0, 4)
    return out


# ---------------------------------------------------------------------------
# 5.  Models
#
# Two floors, one earned-complexity control, one constrained GBM, and two
# interpretable ceilings.  If the interpretable model matches the GBM then the
# complexity was not earned and the thesis should say so.
# ---------------------------------------------------------------------------

@dataclass
class Design:
    """A fitted feature matrix, shared by every model in one run."""
    num: list[str]
    cat: list[str]
    Xtr: np.ndarray
    Xte: np.ndarray
    names: list[str]
    ytr: np.ndarray
    yte: np.ndarray
    cost_te: np.ndarray
    monotone: list[int] = field(default_factory=list)


def make_design(tr: pd.DataFrame, te: pd.DataFrame, num: list[str],
                cat: list[str]) -> Design:
    """One-hot the categoricals on levels seen in training only."""
    names = list(num)
    blocks_tr = [tr[num].astype(float).to_numpy()]
    blocks_te = [te[num].astype(float).to_numpy()]
    for c in cat:
        levels = [l for l in tr[c].dropna().unique()]
        # levels carrying under 20 training resources are pooled; a level seen
        # 3 times is a memorised resource id, not a category.
        counts = tr[c].value_counts()
        levels = [l for l in levels if counts.get(l, 0) >= 20]
        for l in levels:
            names.append(f"{c}={l}")
            blocks_tr.append((tr[c] == l).to_numpy().astype(float).reshape(-1, 1))
            blocks_te.append((te[c] == l).to_numpy().astype(float).reshape(-1, 1))
        names.append(f"{c}=__other__")
        blocks_tr.append((~tr[c].isin(levels)).to_numpy().astype(float).reshape(-1, 1))
        blocks_te.append((~te[c].isin(levels)).to_numpy().astype(float).reshape(-1, 1))
    Xtr = np.hstack([b if b.ndim == 2 else b.reshape(-1, 1) for b in blocks_tr])
    Xte = np.hstack([b if b.ndim == 2 else b.reshape(-1, 1) for b in blocks_te])
    Xtr = np.nan_to_num(Xtr, nan=0.0, posinf=0.0, neginf=0.0)
    Xte = np.nan_to_num(Xte, nan=0.0, posinf=0.0, neginf=0.0)
    mono = [MONOTONE.get(n, 0) for n in names]
    return Design(num, cat, Xtr, Xte, names, tr["y"].to_numpy(),
                  te["y"].to_numpy(), te["cost"].to_numpy(), mono)


def fit_majority(d: Design):
    return np.full(len(d.yte), float(d.ytr.mean())), None


def fit_random(d: Design):
    rng = np.random.default_rng(RANDOM_SEED)
    return rng.random(len(d.yte)), None


def fit_elasticnet(d: Design):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(d.Xtr)
    m = LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5,
                           C=0.1, max_iter=3000, random_state=RANDOM_SEED)
    m.fit(sc.transform(d.Xtr), d.ytr)
    return m.predict_proba(sc.transform(d.Xte))[:, 1], (m, sc)


def fit_lightgbm(d: Design, monotone: bool = True):
    import lightgbm as lgb
    params = dict(n_estimators=400, learning_rate=0.05, num_leaves=31,
                  min_child_samples=40, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, random_state=RANDOM_SEED, verbose=-1)
    if monotone:
        params["monotone_constraints"] = d.monotone
    m = lgb.LGBMClassifier(**params)
    m.fit(d.Xtr, d.ytr, feature_name=[n.replace(":", "_") for n in d.names])
    return m.predict_proba(d.Xte)[:, 1], m


def fit_tree(d: Design):
    from sklearn.tree import DecisionTreeClassifier
    m = DecisionTreeClassifier(max_depth=3, min_samples_leaf=50,
                               random_state=RANDOM_SEED)
    m.fit(d.Xtr, d.ytr)
    return m.predict_proba(d.Xte)[:, 1], m


def fit_ebm(d: Design):
    from interpret.glassbox import ExplainableBoostingClassifier
    m = ExplainableBoostingClassifier(
        feature_names=[n.replace(":", "_") for n in d.names],
        interactions=0, random_state=RANDOM_SEED, max_bins=128,
        outer_bags=4, inner_bags=0)
    m.fit(d.Xtr, d.ytr)
    return m.predict_proba(d.Xte)[:, 1], m


MODELS = {
    "majority_class": fit_majority,
    "random": fit_random,
    "elasticnet_logreg": fit_elasticnet,
    "lightgbm_monotone": lambda d: fit_lightgbm(d, monotone=True),
    "lightgbm_unconstrained": lambda d: fit_lightgbm(d, monotone=False),
    "ebm_interpretable": fit_ebm,
    "tree_depth3": fit_tree,
}


# A constant score has no top-k: every ordering of the tied rows is equally
# valid, and argsort would silently return whichever rows happen to sit first
# in the frame.  The floors are therefore averaged over FLOOR_REPEATS random
# tie-breaks, which is the expectation a floor is supposed to report.
FLOOR_REPEATS = 25
STOCHASTIC = {"majority_class", "random"}


def run_models(d: Design, feature_set: str) -> tuple[pd.DataFrame, dict]:
    rows, fitted = [], {}
    for name, fn in MODELS.items():
        score, m = fn(d)
        fitted[name] = (score, m)
        rec = {"model": name, "feature_set": feature_set,
               "n_features": len(d.names), "n_train": int(len(d.ytr)),
               "train_pos_rate": round(float(d.ytr.mean()), 6)}
        if name in STOCHASTIC:
            rng = np.random.default_rng(RANDOM_SEED)
            acc = []
            for _ in range(FLOOR_REPEATS):
                jitter = rng.random(len(score)) * 1e-9
                acc.append(dollar_metrics(d.yte, score + jitter, d.cost_te))
            mean = {k: (round(float(np.mean([a[k] for a in acc])), 4)
                        if isinstance(acc[0][k], (int, float, np.floating))
                        and np.isfinite(acc[0][k]) else acc[0][k])
                    for k in acc[0]}
            rec.update(mean)
            rec["note"] = f"mean over {FLOOR_REPEATS} random tie-breaks"
        else:
            rec.update(dollar_metrics(d.yte, score, d.cost_te))
            rec["note"] = ""
        rows.append(rec)
    return pd.DataFrame(rows), fitted


# ---------------------------------------------------------------------------
# 6.  Ablation - the H4 test
# ---------------------------------------------------------------------------

def ablation(tr, te, num, cat) -> pd.DataFrame:
    """Each row: one feature block removed, and what it cost in dw precision@50."""
    blocks = {
        "full": [],
        "minus_two_axis": TWO_AXIS_BLOCK + ["log_alloc_demand_missing"],
        "minus_resource_hours_derived": DERIVED_NUMERIC,
        "minus_shape": ["flatness", "cost_cv", "duty_cycle"],
        "minus_cost_and_size": ["cost", "billed_hours", "wall_hours"],
        "minus_service_and_lifecycle": ["service", "lifecycle_class"],
        "two_axis_only": [c for c in num + cat if c not in TWO_AXIS_BLOCK],
    }
    rows = []
    base = {}
    for label, drop in blocks.items():
        n2 = [c for c in num if c not in drop]
        c2 = [c for c in cat if c not in drop]
        if not n2 and not c2:
            continue
        d = make_design(tr, te, n2, c2)
        res, _ = run_models(d, label)
        for rec in res.to_dict("records"):
            key = rec["model"]
            if label == "full":
                base[key] = rec
            row = {
                "ablation": label,
                "removed": ",".join(drop) if drop else "(nothing)",
                "model": key,
                "n_features": rec["n_features"],
                "dw_precision_at_50": rec["dw_precision_at_50"],
                "dw_recall_at_50": rec["dw_recall_at_50"],
                "caught_usd_at_50": rec["caught_usd_at_50"],
                "precision_at_50": rec["precision_at_50"],
                "pr_auc": rec["pr_auc"],
                "roc_auc": rec["roc_auc"],
            }
            if key in base and label != "full":
                row["delta_dw_precision_at_50"] = round(
                    rec["dw_precision_at_50"] - base[key]["dw_precision_at_50"], 4)
                row["delta_pr_auc"] = round(rec["pr_auc"] - base[key]["pr_auc"], 4)
                row["delta_caught_usd_at_50"] = round(
                    rec["caught_usd_at_50"] - base[key]["caught_usd_at_50"], 2)
            else:
                row["delta_dw_precision_at_50"] = 0.0
                row["delta_pr_auc"] = 0.0
                row["delta_caught_usd_at_50"] = 0.0
            rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 7.  SHAP
# ---------------------------------------------------------------------------

def shap_report(model, d: Design, n_sample: int = 4000) -> pd.DataFrame:
    import shap
    rng = np.random.default_rng(RANDOM_SEED)
    idx = rng.choice(len(d.Xte), size=min(n_sample, len(d.Xte)), replace=False)
    X = d.Xte[idx]
    sv = shap.TreeExplainer(model).shap_values(X)
    if isinstance(sv, list):
        sv = sv[1]
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    out = pd.DataFrame({
        "feature": d.names,
        "mean_abs_shap": np.abs(sv).mean(axis=0),
    })
    # sign agreement: does SHAP rise with the feature, as the constraint says
    # it should?  Spearman between feature value and its own SHAP value.
    corr = []
    for j in range(len(d.names)):
        x, s = X[:, j], sv[:, j]
        if np.std(x) == 0 or np.std(s) == 0:
            corr.append(np.nan)
        else:
            corr.append(float(pd.Series(x).corr(pd.Series(s), method="spearman")))
    out["spearman_value_vs_shap"] = np.round(corr, 4)
    out["monotone_constraint"] = [MONOTONE.get(n, 0) for n in d.names]
    out["constraint_agrees"] = [
        "n/a" if m == 0 else
        ("unused" if not np.isfinite(c) or abs(c) < 1e-9 else
         ("yes" if np.sign(c) == np.sign(m) else "NO"))
        for m, c in zip(out["monotone_constraint"], out["spearman_value_vs_shap"])
    ]
    return out.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 7b.  Can the model do the rule's actual job?
#
# R3 carries 98% of the positive class, and its test is gp2 versus gp3.  If the
# model separates EBS volumes from everything else but cannot separate gp2 from
# gp3, then it has learned "this is a volume", not "this is waste", and its
# headline PR-AUC is a statement about the service mix of the estate.  This is
# the decisive diagnostic for the phase question, so it is measured directly.
# ---------------------------------------------------------------------------

def volume_type_discrimination(con, te: pd.DataFrame, score: np.ndarray) -> dict:
    from sklearn.metrics import average_precision_score, roc_auc_score
    vt = con.execute("""
        SELECT line_item_resource_id AS resource_id,
               max(CASE WHEN line_item_usage_type LIKE '%VolumeUsage.gp2%'
                        THEN 1 ELSE 0 END) AS gp2
        FROM cur WHERE line_item_usage_type LIKE '%VolumeUsage.gp%'
        GROUP BY 1
    """).fetchdf()
    t = te[["resource_id", "cost"]].copy()
    t["score"] = score
    v = t.merge(vt, on="resource_id", how="inner")
    out = {"n_test_volumes": int(len(v)), "n_gp2": int(v["gp2"].sum()),
           "n_gp3": int((1 - v["gp2"]).sum())}
    if 0 < v["gp2"].sum() < len(v):
        out["gp2_vs_gp3_roc_auc"] = round(float(roc_auc_score(v["gp2"], v["score"])), 4)
        out["gp2_vs_gp3_pr_auc"] = round(float(average_precision_score(v["gp2"], v["score"])), 4)
        out["gp2_base_rate"] = round(float(v["gp2"].mean()), 4)
    # and the comparison: volumes versus everything else
    t["is_vol"] = t["resource_id"].isin(vt["resource_id"]).astype(int)
    if 0 < t["is_vol"].sum() < len(t):
        out["volume_vs_rest_roc_auc"] = round(float(roc_auc_score(t["is_vol"], t["score"])), 4)
    return out


# ---------------------------------------------------------------------------
# 8.  Does the model find waste the rules missed?
# ---------------------------------------------------------------------------

def missed_waste(con, te: pd.DataFrame, score: np.ndarray, top_n: int = 25):
    """Highest-scoring test resources the rules did NOT flag, with evidence."""
    t = te.copy()
    t["score"] = score
    unflagged = t[t["y"] == 0].sort_values("score", ascending=False).head(top_n)
    ids = list(unflagged["resource_id"])
    if not ids:
        return unflagged, pd.DataFrame()
    quoted = ",".join("'" + i.replace("'", "''") + "'" for i in ids)
    ut = con.execute(f"""
        SELECT line_item_resource_id AS resource_id,
               line_item_usage_type  AS usage_type,
               any_value(line_item_product_code) AS service,
               any_value(pricing_term)           AS pricing_term,
               count(*)                          AS n_lines,
               round(sum(line_item_usage_amount), 4) AS usage_amount,
               round(sum(line_item_unblended_cost), 6) AS cost
        FROM cur WHERE line_item_resource_id IN ({quoted})
        GROUP BY 1, 2 ORDER BY 1, 7 DESC
    """).fetchdf()
    return unflagged, ut


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def describe_labels(df: pd.DataFrame, per_rule: pd.DataFrame, tag: str) -> dict:
    n, npos = len(df), int(df["y"].sum())
    cw = df.loc[df.y == 1, "cost"].sum() / df["cost"].sum()
    print(f"\n    --- label set: {tag} ---")
    print(f"    resources {n:,} | positive {npos:,} ({npos / n:.4%}) | "
          f"negative {n - npos:,} ({1 - npos / n:.4%})")
    print(f"    cost-weighted positive share {cw:.4%}")
    print(per_rule.to_string(index=False))
    biggest = per_rule.iloc[0]
    print(f"    {biggest.rule_id} alone is {biggest.n_resources / npos:.2%} "
          f"of the positive class and {biggest.observed_cost_usd / df.loc[df.y == 1, 'cost'].sum():.2%} "
          f"of positive cost.")
    return {"label_set": tag, "n_resources": n, "n_positive": npos,
            "positive_rate": round(npos / n, 6),
            "cost_weighted_positive_share": round(float(cw), 6)}


def main() -> None:
    con = duckdb.connect(str(DB_PATH), read_only=True)
    print("=" * 78)
    print("PHASE 5 - THE WASTE MODEL")
    print("=" * 78)

    prof = build_features(con)

    # --- 1. labels ---------------------------------------------------------
    print(f"\n[1] LABELS  positive = flagged by a {'/'.join(POSITIVE_CONFIDENCES)} rule")
    print(f"    Compute Optimizer labels available: {COMPUTE_OPTIMIZER_AVAILABLE}")
    balance = []
    frames = {}
    for tag, excl in LABEL_SETS.items():
        _, per_rule = load_labels(excl)
        d = attach_labels(prof, excl)
        frames[tag] = d
        balance.append(describe_labels(d, per_rule, tag))

    # --- 2. features -------------------------------------------------------
    print(f"\n[2] FEATURES  {len(PROFILE_NUMERIC + PROFILE_BOOL + PROFILE_CAT)} "
          f"from resource_profile + {len(DERIVED_NUMERIC)} derived from resource_hours")
    print("\n    never built (the rule's own test expressed as a column):")
    for k, v in NEVER_BUILT.items():
        print(f"      - {k}\n          {v}")

    # --- 3. leakage audit on BOTH label sets ------------------------------
    print("\n[3] LEAKAGE AUDIT")
    audits, drops, flags = {}, {}, {}
    for tag, excl in LABEL_SETS.items():
        a, dr, fl, conf = leakage_audit(frames[tag], excl)
        a["label_set"] = tag
        audits[tag], drops[tag], flags[tag] = a, dr, fl
        top = (a[(a.rule_id != "ANY") & a.testable]
               .sort_values("max_f1", ascending=False)
               .groupby("feature", as_index=False).first()
               .sort_values("max_f1", ascending=False))
        print(f"\n    --- {tag} --- testable rules (n >= {MIN_RULE_POSITIVES}): "
              f"{sorted(a.loc[a.testable & (a.rule_id != 'ANY'), 'rule_id'].unique())}")
        print(top[["feature", "rule_id", "n_rule_positives",
                   "f1_depth1_feature_alone", "f1_depth2_service_x_feature",
                   "max_f1"]].head(12).to_string(index=False))
        print(f"    threshold cross-fitted F1 >= {RECONSTRUCTION_F1}")
        for k, v in dr.items():
            print(f"      DROPPED {k}: {v}")
        for k, v in fl.items():
            print(f"      FLAGGED {k}: {v}")
        if len(conf):
            print("      CONFOUNDED (kept - the rule does not consult these; "
                  "they identify the resource class the rule targets):")
            print(conf[["feature", "rule_id", "max_f1"]].to_string(index=False))

    eval_rows, abl_all, shap_out, vol_diag = [], [], None, {}
    split_note = {}
    for tag, excl in LABEL_SETS.items():
        df = frames[tag]
        dropped, flagged = drops[tag], flags[tag]
        num, cat = feature_columns(df, set(dropped))
        tr, te, cut = temporal_split(df)
        primary = tag == PRIMARY_LABEL_SET
        print(f"\n{'=' * 78}\n[4] TEMPORAL SPLIT - label set {tag}"
              f"{'  (PRIMARY)' if primary else ''}")
        print(f"    first_hour quantile {SPLIT_QUANTILE}, cut {cut}")
        print(f"    train {len(tr):,} res, {int(tr.y.sum()):,} pos ({tr.y.mean():.3%}), "
              f"${tr.cost.sum():,.2f}   |   test {len(te):,} res, "
              f"{int(te.y.sum()):,} pos ({te.y.mean():.3%}), ${te.cost.sum():,.2f}")
        trr = pd.Series([r for x in tr.loc[tr.y == 1, "rules"] for r in x.split("|")]).value_counts()
        ter = pd.Series([r for x in te.loc[te.y == 1, "rules"] for r in x.split("|")]).value_counts()
        print(f"    rules in TRAIN: {dict(trr)}")
        print(f"    rules in TEST : {dict(ter)}")
        print(f"    positive cost in test ${te.loc[te.y == 1, 'cost'].sum():,.2f} of "
              f"${te.cost.sum():,.2f}; recoverable in test "
              f"${te['recoverable_usd'].sum():,.2f}")
        split_note[tag] = dict(cut=str(cut), train_n=len(tr), test_n=len(te),
                               test_rules=dict(ter))

        d = make_design(tr, te, num, cat)
        res, fitted = run_models(d, "full")
        print(f"\n[5] MODELS ({len(d.names)} columns after one-hot)")
        show = ["model", "pr_auc", "roc_auc", "precision_at_50", "dw_precision_at_50",
                "dw_recall_at_50", "caught_usd_at_50", "precision_at_base_rate",
                "recall_at_base_rate"]
        print(res[show].to_string(index=False))
        res["label_set"] = tag
        res["variant"] = "full"
        eval_rows.append(res)

        lc = list(flagged)
        if lc:
            d_lc = make_design(tr, te, [c for c in num if c not in lc],
                               [c for c in cat if c not in lc])
            res_lc, _ = run_models(d_lc, "leak_controlled")
            print(f"\n[5b] LEAK-CONTROLLED - also drop {lc} "
                  f"(kept in the main model because the brief fixes the feature "
                  f"list, but they encode R1's eligibility gate verbatim)")
            print(res_lc[show].to_string(index=False))
            res_lc["label_set"] = tag
            res_lc["variant"] = "leak_controlled"
            eval_rows.append(res_lc)

        if primary:
            print("\n[6] ABLATION (H4: the two-axis block)")
            abl = ablation(tr, te, num, cat)
            abl["label_set"] = tag
            abl_all.append(abl)
            piv = abl[abl.model.isin(["lightgbm_monotone", "ebm_interpretable",
                                      "elasticnet_logreg", "tree_depth3"])]
            print(piv[["ablation", "model", "n_features", "dw_precision_at_50",
                       "delta_dw_precision_at_50", "caught_usd_at_50",
                       "pr_auc", "delta_pr_auc"]].to_string(index=False))

            print("\n[7] SHAP on lightgbm_monotone")
            sh = shap_report(fitted["lightgbm_monotone"][1], d)
            sh["model"] = "lightgbm_monotone"
            print(sh.head(15).to_string(index=False))
            print("\n    monotonic constraint check (prior declared before fitting):")
            print(sh[sh.monotone_constraint != 0][
                ["feature", "mean_abs_shap", "spearman_value_vs_shap",
                 "monotone_constraint", "constraint_agrees"]].to_string(index=False))
            # A constrained model agreeing with its own constraint is close to
            # tautological: the constraint forced the direction. The honest
            # test is whether the UNCONSTRAINED model picks the same sign.
            shu = shap_report(fitted["lightgbm_unconstrained"][1], d)
            shu["model"] = "lightgbm_unconstrained"
            print("\n    same three features in the UNCONSTRAINED model - this is "
                  "the real test, the constrained model was forced to agree:")
            print(shu[shu.monotone_constraint != 0][
                ["feature", "mean_abs_shap", "spearman_value_vs_shap",
                 "monotone_constraint", "constraint_agrees"]].to_string(index=False))
            tot = sh["mean_abs_shap"].sum()
            con_share = sh.loc[sh.monotone_constraint != 0, "mean_abs_shap"].sum() / tot
            print(f"\n    the three constrained features carry {con_share:.2%} of total "
                  f"mean |SHAP| in the constrained model.")
            shap_out = pd.concat([sh, shu], ignore_index=True)

            print("\n[7b] CAN THE MODEL DO R3's ACTUAL JOB (gp2 vs gp3)?")
            vd = volume_type_discrimination(con, te, fitted["lightgbm_monotone"][0])
            for k, v in vd.items():
                print(f"    {k}: {v}")
            vol_diag = vd

            print("\n[8] DOES THE MODEL FIND WASTE THE RULES MISSED?")
            unflagged, ut = missed_waste(con, te, fitted["lightgbm_monotone"][0],
                                         top_n=25)
            cols = ["resource_id", "service", "region", "cost", "billed_hours",
                    "wall_hours", "duty_cycle", "flatness", "demand_share",
                    "lifecycle_class", "score"]
            print("    top 25 unflagged test resources by model score:")
            print(unflagged[cols].to_string(index=False))
            print(f"\n    their combined observed cost: ${unflagged['cost'].sum():,.2f} "
                  f"({unflagged['cost'].sum() / te.cost.sum():.3%} of test cost)")
            print("\n    usage types carried by those resources:")
            print(ut.to_string(index=False))
            print("\n    same question, dollar-first: highest-cost unflagged test "
                  "resources and where the model ranked them:")
            t2 = te.copy()
            t2["score"] = fitted["lightgbm_monotone"][0]
            t2["rank"] = (-t2["score"]).rank(method="min").astype(int)
            big = t2[t2.y == 0].sort_values("cost", ascending=False).head(15)
            print(big[cols + ["rank"]].to_string(index=False))

    out = pd.concat(eval_rows, ignore_index=True)
    out["split_quantile"] = SPLIT_QUANTILE
    out["label_definition"] = (
        f"positive = hit by a {'/'.join(POSITIVE_CONFIDENCES)}-confidence rule "
        f"in reports/waste_ledger.csv")
    out["primary_label_set"] = PRIMARY_LABEL_SET
    out["split_cut"] = out["label_set"].map(lambda t: split_note[t]["cut"])
    out["dropped_features"] = out["label_set"].map(
        lambda t: ";".join(drops[t]) or "(none)")
    out["flagged_features"] = out["label_set"].map(
        lambda t: ";".join(flags[t]) or "(none)")
    for k, v in vol_diag.items():
        out[k] = v
    for rec in balance:
        m = out["label_set"] == rec["label_set"]
        out.loc[m, "cost_weighted_positive_share"] = rec["cost_weighted_positive_share"]
    out.to_csv(EVAL_OUT, index=False)
    pd.concat(abl_all, ignore_index=True).to_csv(ABLATION_OUT, index=False)
    # Only the two outputs this phase owns are written.  The leakage audit and
    # the SHAP table are printed above and regenerate deterministically from
    # this module; the features they caused to be dropped are recorded in the
    # dropped_features and flagged_features columns of waste_model_eval.csv.
    print(f"\nwrote {EVAL_OUT}")
    print(f"wrote {ABLATION_OUT}")
    con.close()


if __name__ == "__main__":
    main()
