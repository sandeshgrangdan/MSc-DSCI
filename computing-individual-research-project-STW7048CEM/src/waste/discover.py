"""Phase 6 - unsupervised discovery of billing-behaviour structure.

Why this module exists
----------------------
Phase 5 tried to learn waste supervised, with labels taken from the deterministic
rules engine (reports/waste_ledger.csv).  That is circular by construction: the
rules are deterministic functions of the very resource_profile columns a model
would train on, so any feature able to predict the label is reconstructing the
rule that produced it.  Task 1 here measures that circularity instead of
asserting it - one small tree per (rule, feature) pair, AUC reported.

Tasks 2-4 replace the supervised model with something that cannot be circular,
because it never sees a label: cost-weighted clustering of resources on billing
behaviour alone, cross-tabulated afterwards against the rules.

Run:  python -m src.waste.discover
Reads the warehouse READ-ONLY.  Writes only the four CSVs under reports/.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, roc_auc_score, silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from src.config import DB_PATH as _DB_PATH

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[2]
DB = _DB_PATH
REPORTS = ROOT / "reports"
LEDGER = REPORTS / "waste_ledger.csv"
SUMMARY = REPORTS / "waste_summary.csv"

SEED = 20260920
K_GRID = range(2, 13)
N_SIL_SEEDS = 5
N_TOP_MISSED = 25

# Billing-behaviour features used for clustering.  Deliberately excludes cost
# itself (cost is the weight, not an axis) and every identity column.
# log_alloc_demand is deliberately NOT here.  It is log(alloc / demand) and is
# NULL for the 30,541 resources with no demand cost at all - 73% of the estate.
# Any fill value for those is an invented number parked at one extreme of the
# axis, and it would dominate the geometry.  demand_share plus no_demand_axis
# carry the same information without inventing anything.
CLUSTER_FEATURES = [
    "duty_cycle",
    "cost_cv",
    "flatness",
    "demand_share",
    "no_demand_axis",
    "weekend_excess",
    "hod_cv",
    "log_lifespan",
    "max_gap_frac",
    "log_n_gaps",
    "lifetime_trend",
]


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def connect() -> duckdb.DuckDBPyConnection:
    return duckdb.connect(str(DB), read_only=True)


def load_profile(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    return con.execute("SELECT * FROM resource_profile").fetchdf()


def load_hourly_shape(con: duckdb.DuckDBPyConnection) -> pd.DataFrame:
    """Per-resource shape statistics derived from the hourly series.

    Nothing here touches a label; these are pure descriptions of the bill.
    """
    base = con.execute(
        """
        WITH h AS (
            SELECT resource_id, hour, cost,
                   extract('dow'  FROM hour) AS dow,
                   extract('hour' FROM hour) AS hod,
                   epoch(hour) / 3600.0      AS t
            FROM resource_hours
        )
        SELECT resource_id,
               count(*)                                                   AS n_hours,
               sum(cost)                                                  AS tot_cost,
               avg(cost)                                                  AS mean_cost,
               sum(CASE WHEN dow IN (0, 6) THEN cost ELSE 0 END)          AS weekend_cost,
               count(CASE WHEN dow IN (0, 6) THEN 1 END)                  AS weekend_hours,
               regr_slope(cost, t)                                        AS slope_per_hour
        FROM h
        GROUP BY 1
        """
    ).fetchdf()

    hod = con.execute(
        """
        WITH m AS (
            SELECT resource_id, extract('hour' FROM hour) AS hod, avg(cost) AS c
            FROM resource_hours GROUP BY 1, 2
        )
        SELECT resource_id,
               count(*)                                   AS n_hod_covered,
               stddev_pop(c) / nullif(avg(c), 0)          AS hod_cv,
               max(c) / nullif(avg(c), 0)                 AS hod_peak_ratio
        FROM m GROUP BY 1
        """
    ).fetchdf()

    gaps = con.execute(
        """
        WITH o AS (
            SELECT resource_id, hour,
                   lag(hour) OVER (PARTITION BY resource_id ORDER BY hour) AS prev
            FROM resource_hours
        )
        SELECT resource_id,
               coalesce(max(CASE WHEN prev IS NOT NULL
                                 THEN date_diff('hour', prev, hour) - 1 END), 0) AS max_gap_hours,
               count(CASE WHEN prev IS NOT NULL
                          AND date_diff('hour', prev, hour) > 1 THEN 1 END)      AS n_gaps
        FROM o GROUP BY 1
        """
    ).fetchdf()

    return base.merge(hod, on="resource_id", how="left").merge(gaps, on="resource_id", how="left")


def build_features(profile: pd.DataFrame, shape: pd.DataFrame) -> pd.DataFrame:
    df = profile.merge(shape, on="resource_id", how="left")

    df["wall_hours"] = df["wall_hours"].clip(lower=1)
    df["log_lifespan"] = np.log10(df["wall_hours"])

    # Weekend excess: share of cost falling at the weekend minus the share of
    # covered hours that are weekend hours.  Zero for a resource that bills
    # uniformly; negative for a weekday-only workload.  Not a ratio, so it is
    # defined even for resources that never saw a weekend.
    wshare_cost = df["weekend_cost"] / df["tot_cost"].replace(0, np.nan)
    wshare_hours = df["weekend_hours"] / df["n_hours"].replace(0, np.nan)
    df["weekend_excess"] = (wshare_cost - wshare_hours).fillna(0.0)

    df["hod_cv"] = df["hod_cv"].fillna(0.0).clip(0, 5)
    df["max_gap_frac"] = (df["max_gap_hours"] / df["wall_hours"]).clip(0, 1).fillna(0.0)
    df["log_n_gaps"] = np.log10(df["n_gaps"].fillna(0) + 1.0)

    # Relative drift over the resource's own lifetime, capped: how much the
    # hourly charge moved from start to end as a multiple of its own mean.
    denom = df["mean_hourly_cost"].replace(0, np.nan)
    df["lifetime_trend"] = (
        (df["slope_per_hour"] * df["wall_hours"] / denom).fillna(0.0).clip(-3, 3)
    )

    # NULL demand_share means the service/usage-type family emits no demand axis
    # in this CUR at all - the bill COULD NOT have shown demand.  That is not a
    # zero and it is not missing at random, so it gets its own dimension rather
    # than a silent imputation.  pure_allocation (demand axis exists, this
    # resource shows none) is the other half of the same signal.
    df["no_demand_axis"] = df["demand_share"].isna().astype(float)
    df["demand_share"] = df["demand_share"].fillna(0.0)
    df["cost_cv"] = df["cost_cv"].fillna(0.0).clip(0, 10)
    df["flatness"] = df["flatness"].fillna(1.0)

    return df


# ---------------------------------------------------------------------------
# Task 1 - leakage matrix
# ---------------------------------------------------------------------------

def _cv_auc(x: np.ndarray, y: np.ndarray, depth: int, seed: int = SEED) -> tuple[float, str]:
    """AUC of a depth-limited tree on this feature alone.

    5-fold stratified CV where there are enough positives for it, otherwise
    in-sample (flagged, because an in-sample AUC on a tree is optimistic).
    """
    n_pos = int(y.sum())
    clf = DecisionTreeClassifier(max_depth=depth, random_state=seed)
    if n_pos >= 10:
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        preds = np.zeros(len(y), dtype=float)
        for tr, te in skf.split(x, y):
            clf.fit(x[tr], y[tr])
            preds[te] = clf.predict_proba(x[te])[:, 1]
        try:
            return float(roc_auc_score(y, preds)), "cv5"
        except ValueError:
            return float("nan"), "cv5"
    clf.fit(x, y)
    try:
        return float(roc_auc_score(y, clf.predict_proba(x)[:, 1])), "in_sample"
    except ValueError:
        return float("nan"), "in_sample"


def leakage_matrix(profile: pd.DataFrame, ledger: pd.DataFrame) -> pd.DataFrame:
    """For every (rule, resource_profile feature) pair: can the feature alone
    reconstruct the rule's selection?  AUC near 1.0 means definitionally leaky.
    """
    p = profile.copy()
    p["first_epoch"] = p["first_hour"].astype("int64") / 1e9
    p["last_epoch"] = p["last_hour"].astype("int64") / 1e9
    p["pure_allocation_f"] = p["pure_allocation"].astype(float)

    numeric = [
        "billed_hours", "wall_hours", "cost", "alloc_cost", "demand_cost",
        "idle_cost", "other_cost", "mean_hourly_cost", "sd_hourly_cost",
        "max_hourly_cost", "min_hourly_cost", "duty_cycle", "cost_cv",
        "flatness", "demand_share", "log_alloc_demand", "pure_allocation_f",
        "first_epoch", "last_epoch",
    ]
    categorical = ["service", "instance_type", "region", "lifecycle_class"]

    flagged = {rid: set() for rid in p["resource_id"]}
    for rid, grp in ledger.groupby("resource_id"):
        if rid in flagged:
            flagged[rid] = set(grp["rule_id"])

    rules = sorted(ledger["rule_id"].unique())
    rows: list[dict] = []

    for rule in rules + ["ANY"]:
        if rule == "ANY":
            y = p["resource_id"].map(lambda r: len(flagged[r]) > 0).to_numpy().astype(int)
        else:
            y = p["resource_id"].map(lambda r, k=rule: k in flagged[r]).to_numpy().astype(int)
        n_pos = int(y.sum())
        if n_pos == 0:
            continue
        pos_cost = float(p.loc[y.astype(bool), "cost"].sum())

        for feat in numeric:
            col = p[feat].to_numpy(dtype=float)
            missing = np.isnan(col).mean()
            x = np.nan_to_num(col, nan=np.nanmin(col) - 1.0 if np.isfinite(np.nanmin(col)) else 0.0)
            x = x.reshape(-1, 1)
            # Rank AUC of the raw value, direction-free: the best a monotone
            # single-threshold rule could do.
            try:
                raw = float(roc_auc_score(y, x[:, 0]))
                raw = max(raw, 1.0 - raw)
            except ValueError:
                raw = float("nan")
            a1, m1 = _cv_auc(x, y, 1)
            a2, m2 = _cv_auc(x, y, 2)
            rows.append({
                "rule_id": rule, "feature": feat, "feature_kind": "numeric",
                "n_rule_positives": n_pos, "positive_cost_usd": round(pos_cost, 2),
                "frac_missing": round(float(missing), 4),
                "auc_raw_threshold": round(raw, 4) if raw == raw else np.nan,
                "auc_tree_depth1": round(a1, 4) if a1 == a1 else np.nan,
                "auc_tree_depth2": round(a2, 4) if a2 == a2 else np.nan,
                "max_auc": round(float(np.nanmax([raw, a1, a2])), 4),
                "eval": m2,
            })

        for feat in categorical:
            dummies = pd.get_dummies(p[feat].astype(str), prefix=feat)
            x = dummies.to_numpy(dtype=float)
            a1, m1 = _cv_auc(x, y, 1)
            a2, m2 = _cv_auc(x, y, 2)
            # Best single category, as a raw membership indicator.
            best = np.nan
            for c in range(x.shape[1]):
                if x[:, c].sum() == 0:
                    continue
                try:
                    v = float(roc_auc_score(y, x[:, c]))
                except ValueError:
                    continue
                v = max(v, 1.0 - v)
                best = v if best != best else max(best, v)
            rows.append({
                "rule_id": rule, "feature": feat, "feature_kind": "categorical",
                "n_rule_positives": n_pos, "positive_cost_usd": round(pos_cost, 2),
                "frac_missing": 0.0,
                "auc_raw_threshold": round(best, 4) if best == best else np.nan,
                "auc_tree_depth1": round(a1, 4) if a1 == a1 else np.nan,
                "auc_tree_depth2": round(a2, 4) if a2 == a2 else np.nan,
                "max_auc": round(float(np.nanmax([best, a1, a2])), 4),
                "eval": m2,
            })

    out = pd.DataFrame(rows)
    out["leaky"] = out["max_auc"] >= 0.95
    out["leak_grade"] = pd.cut(
        out["max_auc"], [-0.01, 0.6, 0.8, 0.95, 0.999, 1.01],
        labels=["none", "weak", "moderate", "severe", "exact"],
    ).astype(str)
    return out.sort_values(["rule_id", "max_auc"], ascending=[True, False])


# ---------------------------------------------------------------------------
# Task 2 - unsupervised discovery
# ---------------------------------------------------------------------------

def _weighted_quantile(v: np.ndarray, w: np.ndarray, p: float) -> float:
    order = np.argsort(v)
    cw = np.cumsum(w[order]) / w.sum()
    return float(v[order][min(int(np.searchsorted(cw, p)), len(v) - 1)])


def scale_features(df: pd.DataFrame, w: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    """Winsorise each feature, then map it onto [0, 1].

    StandardScaler is wrong here.  Several of these features are bounded in
    [0, 1] already and several are heavy-tailed, so z-scoring hands a rare
    outlier a coordinate of +8 and k-means then spends its first split
    isolating a handful of resources.  That is exactly what happened on the
    first pass: silhouette peaked at k=2 on a 79-resource outlier group.
    Clipping to the union of the cost-weighted and unweighted [1, 99]
    percentiles and rescaling to [0, 1] gives every axis the same maximum
    influence on the distance, which is the property k-means needs.
    """
    cols, bounds = [], []
    for c in CLUSTER_FEATURES:
        v = df[c].to_numpy(dtype=float)
        lo = min(_weighted_quantile(v, w, 0.01), float(np.percentile(v, 1)))
        hi = max(_weighted_quantile(v, w, 0.99), float(np.percentile(v, 99)))
        if hi <= lo:
            lo, hi = float(v.min()), float(v.max())
        if hi <= lo:
            hi = lo + 1.0
        cols.append(np.clip((v - lo) / (hi - lo), 0.0, 1.0))
        bounds.append({"feature": c, "winsor_lo": lo, "winsor_hi": hi})
    return np.column_stack(cols), pd.DataFrame(bounds)


def cost_weights(df: pd.DataFrame) -> np.ndarray:
    """Weight by dollars, with a small floor so no resource has zero influence.

    606 persistent resources carry 73.5% of spend; 34,611 sub-day resources
    carry 4.5%.  Unweighted, the cheap churn decides every centroid.
    """
    w = df["cost"].to_numpy(dtype=float).copy()
    w = np.clip(w, 0.0, None)
    floor = np.percentile(w[w > 0], 1) if (w > 0).any() else 1e-6
    return np.maximum(w, floor)


def choose_k(x: np.ndarray, w: np.ndarray) -> pd.DataFrame:
    """Silhouette and inertia across k.

    silhouette_score takes no sample_weight, so it is evaluated on a
    cost-weighted resample - a resource is drawn in proportion to the dollars
    it carries.  Repeated over N_SIL_SEEDS draws so the choice of k is not a
    property of one lucky sample.
    """
    rows = []
    for k in K_GRID:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(x, sample_weight=w)
        sils = []
        for s in range(N_SIL_SEEDS):
            rng = np.random.default_rng(SEED + s)
            idx = rng.choice(len(x), size=min(8000, len(x)), replace=True, p=w / w.sum())
            lab = km.predict(x[idx])
            if len(np.unique(lab)) > 1:
                sils.append(float(silhouette_score(x[idx], lab)))
        rows.append({
            "k": k,
            "inertia_weighted": float(km.inertia_),
            "silhouette_costweighted": float(np.mean(sils)) if sils else np.nan,
            "silhouette_sd_over_seeds": float(np.std(sils)) if sils else np.nan,
        })
    out = pd.DataFrame(rows)
    out["inertia_pct_drop"] = (-out["inertia_weighted"].pct_change() * 100).round(2)
    return out


def run_clustering(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rng = np.random.default_rng(SEED)
    w = cost_weights(df)
    x, bounds = scale_features(df, w)

    diag = choose_k(x, w)
    best_k = int(diag.loc[diag["silhouette_costweighted"].idxmax(), "k"])

    km = KMeans(n_clusters=best_k, n_init=25, random_state=SEED).fit(x, sample_weight=w)
    labels = km.labels_

    # Robustness 1: the same k, unweighted.  If the money and the count agree,
    # the structure is not an artefact of the weighting.
    km_unw = KMeans(n_clusters=best_k, n_init=25, random_state=SEED).fit(x)
    ari_weighting = float(adjusted_rand_score(labels, km_unw.labels_))

    # Robustness 2: Gaussian mixture, fitted on a cost-weighted resample
    # (GaussianMixture takes no sample_weight), scored on everything.
    idx = rng.choice(len(x), size=min(30000, len(x)), replace=True, p=w / w.sum())
    gmm = GaussianMixture(n_components=best_k, covariance_type="full",
                          n_init=5, random_state=SEED).fit(x[idx])
    gmm_labels = gmm.predict(x)
    ari_gmm = float(adjusted_rand_score(labels, gmm_labels))

    # Robustness 3: HDBSCAN on the cost-weighted resample (density method,
    # finds its own k and marks noise).
    sub = rng.choice(len(x), size=min(20000, len(x)), replace=True, p=w / w.sum())
    sub = np.unique(sub)
    hdb = HDBSCAN(min_cluster_size=50, min_samples=10).fit(x[sub])
    hdb_k = int(len(set(hdb.labels_) - {-1}))
    hdb_noise = float((hdb.labels_ == -1).mean())
    ari_hdb = float(adjusted_rand_score(labels[sub], hdb.labels_))

    df = df.copy()
    df["cluster"] = labels
    df["cluster_gmm"] = gmm_labels
    df["cluster_kmeans_unweighted"] = km_unw.labels_

    meta = {
        "k": best_k,
        "diagnostics": diag,
        "ari_costweighted_vs_unweighted": ari_weighting,
        "ari_kmeans_vs_gmm": ari_gmm,
        "ari_kmeans_vs_hdbscan_subsample": ari_hdb,
        "hdbscan_k": hdb_k,
        "hdbscan_noise_frac": hdb_noise,
        "winsor_bounds": bounds,
        "centroids_scaled": km.cluster_centers_,
    }
    return df, diag, meta


def name_cluster(c: pd.Series, top_service: str) -> tuple[str, str]:
    """Plain-language name and reading of a centroid, from its own numbers.

    Ordered cascade over the centroid's billing shape.  top_service is used
    only for the trailing parenthetical, never to decide the name - the name
    has to come from the behaviour, or the clustering is not saying anything.
    """
    duty, flat, cv = c["duty_cycle"], c["flatness"], c["cost_cv"]
    dem, nodem = c["demand_share"], c["no_demand_axis"]
    life, gap, gaps = c["log_lifespan"], c["max_gap_frac"], c["log_n_gaps"]
    hod, trend = c["hod_cv"], c["lifetime_trend"]

    persistent = life >= 3.0           # >= ~1,000 hours, six weeks and up
    short = life < 1.5                 # < ~30 hours
    always_on = duty >= 0.95
    flatish = flat >= 0.85 and cv <= 0.25
    demand_led = dem >= 0.5
    some_demand = dem >= 0.05
    diurnal = hod >= 1.0

    if trend <= -1.5:
        return ("winding-down resource",
                f"Hourly charge collapses across its own lifetime (mean normalised "
                f"trend {trend:+.2f}). Something is already being retired or its "
                f"retention is already shrinking, so the standing cost is falling "
                f"without intervention. Mostly {top_service}.")
    if persistent and always_on and flatish and not some_demand:
        return ("always-on flat allocation, no demand signal",
                f"Bills an identical amount every hour for months (duty cycle "
                f"{duty:.3f}, flatness {flat:.3f}) and never registers a demand-side "
                f"usage type. Capacity is held continuously; the bill records that it "
                f"was reserved, and cannot say whether anything used it. Mostly "
                f"{top_service}.")
    if persistent and always_on and demand_led:
        return ("always-on, demand-led",
                f"Runs continuously and {100 * dem:.0f}% of its cost is demand-side "
                f"usage, so the capacity is demonstrably being exercised. The question "
                f"here is rate, not existence. Mostly {top_service}.")
    if persistent and demand_led and duty >= 0.7:
        return ("long-lived, demand-led",
                f"Present for the whole window and {100 * dem:.0f}% of its cost is "
                f"demand-side metered usage, billed in {100 * duty:.0f}% of the hours "
                f"it spans. The workload is visible in the bill; the standing "
                f"component is the minority of the charge. Mostly {top_service}.")
    if persistent and always_on and diurnal:
        return ("always-on with strong diurnal shape",
                f"Present every hour but the charge swings with time of day "
                f"(hour-of-day cv {hod:.2f}). A metered service tracking a human "
                f"traffic cycle rather than a fixed reservation. Mostly {top_service}.")
    if persistent and always_on and not flatish:
        return ("always-on, variable charge",
                f"Continuously present but the hourly charge moves (cost cv {cv:.2f}, "
                f"flatness {flat:.2f}) - metered, autoscaled, or resized during the "
                f"window. Scaling behaviour is visible in the bill. Mostly "
                f"{top_service}.")
    if persistent and demand_led and duty < 0.5:
        return ("intermittent demand-metered service",
                f"Long-lived but billed in only {100 * duty:.0f}% of the hours it "
                f"spans, and what it does bill is {100 * dem:.0f}% demand-side. This "
                f"is usage-priced service with no standing reservation at all - there "
                f"is nothing here to switch off. Mostly {top_service}.")
    if persistent and diurnal and duty < 0.7:
        return ("bursty metered workload",
                f"Long-lived, billed in {100 * duty:.0f}% of its hours, with a strong "
                f"time-of-day signature (cv {hod:.2f}) and {10 ** gaps - 1:,.0f} "
                f"separate silent gaps. Scheduled or event-driven work. Mostly "
                f"{top_service}.")
    if not short and gap >= 0.15:
        return ("sporadic long-lived allocation",
                f"Spans weeks or months but bills in only {100 * duty:.0f}% of those "
                f"hours, with its longest silence covering {100 * gap:.0f}% of the "
                f"span. Something already stops this; the billed hours are likely "
                f"real work. Mostly {top_service}.")
    if short and demand_led:
        return ("short-lived, fully demand-metered jobs",
                f"Lives hours, bills {100 * dem:.0f}% demand-side usage, then ends. "
                f"Job-shaped: the charge IS the work. Mostly {top_service}.")
    if short and cv >= 0.5:
        return ("short-lived bursty compute",
                f"Lives hours to a day with a strongly varying hourly charge "
                f"(cv {cv:.2f}). Ephemeral batch or autoscaled capacity. Mostly "
                f"{top_service}.")
    if short:
        return ("short-lived flat churn",
                f"Appears, bills a constant rate for a few hours, disappears. Fleet "
                f"churn - individually trivial, collectively {top_service}-dominated "
                f"and numerous.")
    return ("mixed / low-signal",
            f"No dominant billing signature; a residual grouping around "
            f"{top_service}.")


def profile_clusters(df: pd.DataFrame, flag: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total_cost = df["cost"].sum()
    for cl, g in df.groupby("cluster"):
        c = g[CLUSTER_FEATURES].mean()
        top_svc = g.groupby("service")["cost"].sum().idxmax()
        name, reading = name_cluster(c, top_svc)
        fl = flag.reindex(g["resource_id"]).fillna(0.0)
        rows.append({
            "cluster": int(cl),
            "name": name,
            "n_resources": len(g),
            "cost_usd": round(float(g["cost"].sum()), 2),
            "pct_of_resource_cost": round(100.0 * g["cost"].sum() / total_cost, 2),
            "median_cost_usd": round(float(g["cost"].median()), 4),
            "max_cost_usd": round(float(g["cost"].max()), 2),
            "top_service": top_svc,
            "top_service_cost_share": round(
                float(g.groupby("service")["cost"].sum().max() / max(g["cost"].sum(), 1e-9)), 3),
            "dominant_lifecycle": g["lifecycle_class"].value_counts().idxmax(),
            **{f"c_{k}": round(float(v), 4) for k, v in c.items()},
            "n_rule_flagged": int((fl["flagged"] > 0).sum()),
            "pct_rule_flagged": round(100.0 * float((fl["flagged"] > 0).mean()), 2),
            "cost_rule_flagged_usd": round(
                float(g.loc[(fl["flagged"] > 0).to_numpy(), "cost"].sum()), 2),
            "pct_cost_rule_flagged": round(
                100.0 * float(g.loc[(fl["flagged"] > 0).to_numpy(), "cost"].sum()
                              / max(g["cost"].sum(), 1e-9)), 2),
            "n_materially_flagged": int((fl["recoverable"] > 0).sum()),
            "recoverable_claimed_usd": round(float(fl["recoverable"].sum()), 2),
            "interpretation": reading,
        })
    out = pd.DataFrame(rows).sort_values("cost_usd", ascending=False)
    # A name has to identify one cluster, or the interpretation is worthless.
    dup = out["name"].duplicated(keep=False)
    out.loc[dup, "name"] = (out.loc[dup, "name"] + " ("
                            + out.loc[dup, "top_service"] + ")")
    out["waste_shaped"] = (
        (out["c_duty_cycle"] >= 0.9) & (out["c_flatness"] >= 0.85)
        & (out["c_demand_share"] < 0.05) & (out["cost_usd"] >= 500)
    )
    return out


# ---------------------------------------------------------------------------
# Task 4 - what the rules missed
# ---------------------------------------------------------------------------

def purchase_evidence(con: duckdb.DuckDBPyConnection, rid: str) -> dict:
    """Purchase term and the usage types actually carrying the cost.

    This matters for the verdict in a way the resource_profile shape cannot
    show.  A Spot instance is already 70-90% below on-demand and cannot be
    covered by a Savings Plan or a Reserved Instance, so there is no rate
    remedy available even when its billing shape looks like standing capacity.
    """
    df = con.execute(
        """SELECT coalesce(pricing_term, 'unknown')  AS term,
                  line_item_usage_type                AS usage_type,
                  sum(line_item_unblended_cost)       AS cost,
                  sum(line_item_usage_amount)         AS amount
           FROM cur WHERE line_item_resource_id = ?
           GROUP BY 1, 2 ORDER BY 3 DESC""", [rid]
    ).fetchdf()
    tot = float(df["cost"].sum())
    by_term = df.groupby("term")["cost"].sum()
    spot = float(by_term.get("Spot", 0.0))
    top = df.head(3)
    return {
        "purchase_term": by_term.idxmax() if len(by_term) else "unknown",
        "spot_share": round(spot / tot, 4) if tot > 0 else 0.0,
        "top_usage_types": "; ".join(
            f"{r.usage_type} ${r.cost:,.2f} / {r.amount:,.2f} units"
            for r in top.itertuples()),
    }


def describe_series(con: duckdb.DuckDBPyConnection, rid: str, row: pd.Series) -> dict:
    """Pull the actual hourly series and read it back in words."""
    h = con.execute(
        "SELECT hour, cost, alloc_cost, demand_cost FROM resource_hours "
        "WHERE resource_id = ? ORDER BY hour", [rid]
    ).fetchdf()
    if h.empty:
        return {"pattern": "no hourly rows", "n_levels": 0, "monthly": ""}

    h["month"] = h["hour"].dt.to_period("M").astype(str)
    monthly = h.groupby("month")["cost"].sum().round(2)
    lvl = h["cost"].round(6).value_counts()
    n_levels = int((lvl / lvl.sum() > 0.01).sum())
    first_m, last_m = monthly.iloc[0], monthly.iloc[-1]
    span_days = (h["hour"].max() - h["hour"].min()).total_seconds() / 86400.0

    bits = []
    bits.append(f"{len(h):,} billed hours over {span_days:,.0f} days")
    if row["duty_cycle"] >= 0.999:
        bits.append("no unbilled hour in that span")
    else:
        bits.append(f"duty cycle {row['duty_cycle']:.3f}, longest silent gap "
                    f"{int(row['max_gap_hours'])}h")
    if n_levels == 0:
        bits.append(f"no single hourly charge level recurs in even 1% of its hours - "
                    f"the charge varies continuously (min ${h['cost'].min():.5f}, "
                    f"max ${h['cost'].max():.5f})")
    elif n_levels == 1:
        bits.append(f"a single constant hourly charge of ${h['cost'].median():.5f}")
    else:
        bits.append(f"{n_levels} distinct hourly charge levels "
                    f"(min ${h['cost'].min():.5f}, max ${h['cost'].max():.5f})")
    if row["demand_cost"] <= 0:
        bits.append("zero demand-axis cost for its entire life")
    else:
        bits.append(f"demand axis present, {100 * row['demand_share']:.1f}% of its cost")
    if abs(row["weekend_excess"]) < 0.01:
        bits.append("weekends bill exactly like weekdays")
    else:
        bits.append(f"weekend cost share runs {row['weekend_excess']:+.3f} vs its hour share")
    if row["hod_cv"] < 0.02:
        bits.append("no hour-of-day shape at all")
    else:
        bits.append(f"hour-of-day variation cv {row['hod_cv']:.2f}")
    drift = (last_m - first_m) / first_m if first_m else 0.0
    bits.append(f"monthly spend moves {first_m:,.2f} -> {last_m:,.2f} ({drift:+.0%})")

    return {
        "pattern": "; ".join(bits),
        "n_levels": n_levels,
        "monthly": " | ".join(f"{m}:{v:.2f}" for m, v in monthly.items()),
        "span_days": round(span_days, 1),
    }


def assess(row: pd.Series, buy: dict, demand_capable: set[str]) -> tuple[str, str]:
    """Documented, reproducible verdict.

    Deliberately conservative.  The bill can show that capacity was reserved.
    It cannot show that the capacity was unused - there is no CPU or memory
    telemetry in this history - so nothing here is ever graded "is waste".
    """
    svc = row["service"]
    share = float(row["demand_share"])
    flat = row["flatness"] >= 0.9 and row["cost_cv"] <= 0.1
    always = row["duty_cycle"] >= 0.99

    if buy["spot_share"] >= 0.5:
        return ("not waste: spot capacity, no rate remedy",
                f"{100 * buy['spot_share']:.0f}% of this resource's cost is Spot. "
                "Spot is market-cleared at a large discount to on-demand and cannot "
                "be covered by a Savings Plan or a Reserved Instance, so the two "
                "remedies the rules engine can offer - commit, or eliminate - are "
                "unavailable and unpriceable respectively. Its flat always-on billing "
                "shape is a property of a long-running spot request, not evidence of "
                "idleness.")
    if share >= 0.10:
        return ("not waste on this evidence",
                f"{100 * share:.0f}% of its cost is demand-side metered usage - the "
                "resource is demonstrably being exercised, so any saving here is a "
                "rate question, not an idleness one. (See top_usage_types for the "
                "lines carrying the cost; those are ranked by dollars and include "
                "the fixed allocation line, not only the demand ones.)")
    if svc not in demand_capable:
        return ("unverifiable from billing alone",
                f"{svc} emits no demand-side usage type anywhere in this CUR, so the "
                "absence of demand cost is a property of the billing schema, not of "
                "the workload. A fully utilised resource of this service would look "
                "identical on the bill.")
    if always and flat:
        return ("looks like waste, not proven",
                f"Constant hourly charge, never off, and only {100 * share:.1f}% of "
                f"its cost is demand-side although {svc} does emit a demand axis "
                "elsewhere in this estate. That is the billing signature of "
                "reserved-and-unexercised capacity. Caveat: for EC2 the demand axis "
                "is data transfer, not compute, so a CPU-bound instance with no "
                "network traffic is indistinguishable from an idle one here. A warm "
                "standby or a failover replica also looks exactly like this.")
    if row["max_gap_frac"] >= 0.2:
        return ("intermittent, probably intentional",
                "Long silent gaps mean something already stops this resource, so the "
                "hours it does bill are likely real work.")
    return ("inconclusive",
            "Little demand-side cost, but no clean always-on flat signature either; "
            "the billing shape does not support a confident call in either direction.")


def missed_waste(con: duckdb.DuckDBPyConnection, df: pd.DataFrame, flag: pd.DataFrame,
                 waste_clusters: list[int]) -> pd.DataFrame:
    demand_capable = set(
        con.execute(
            "SELECT DISTINCT service FROM usage_type_axis WHERE axis = 'demand'"
        ).fetchdf()["service"]
    )
    fl = flag.reindex(df["resource_id"]).fillna(0.0)
    cand = df[(df["cluster"].isin(waste_clusters)) & (fl["flagged"].to_numpy() == 0)]
    cand = cand.sort_values("cost", ascending=False).head(N_TOP_MISSED)

    rows: list[dict] = []
    for _, r in cand.iterrows():
        d = describe_series(con, r["resource_id"], r)
        buy = purchase_evidence(con, r["resource_id"])
        verdict, note = assess(r, buy, demand_capable)
        rows.append({
            "resource_id": r["resource_id"],
            "service": r["service"],
            "instance_type": r["instance_type"],
            "region": r["region"],
            "cost_usd": round(float(r["cost"]), 2),
            "annualised_usd": round(float(r["cost"]) * 365.0 / 508.0, 2),
            "cluster": int(r["cluster"]),
            "lifecycle_class": r["lifecycle_class"],
            "duty_cycle": round(float(r["duty_cycle"]), 4),
            "flatness": round(float(r["flatness"]), 4),
            "cost_cv": round(float(r["cost_cv"]), 4),
            "demand_cost_usd": round(float(r["demand_cost"]), 4),
            "demand_share": round(float(r["demand_share"]), 4),
            "purchase_term": buy["purchase_term"],
            "spot_share": buy["spot_share"],
            "top_usage_types": buy["top_usage_types"],
            "still_billing_at_end": bool(
                r["last_hour"] >= df["last_hour"].max() - pd.Timedelta(days=1)),
            "billing_pattern": d["pattern"],
            "monthly_trajectory": d["monthly"],
            "verdict": verdict,
            "analyst_note": note,
        })
    return pd.DataFrame(rows, columns=[
        "resource_id", "service", "instance_type", "region", "cost_usd",
        "annualised_usd", "cluster", "lifecycle_class", "duty_cycle", "flatness",
        "cost_cv", "demand_cost_usd", "demand_share", "purchase_term", "spot_share",
        "top_usage_types", "still_billing_at_end", "billing_pattern",
        "monthly_trajectory", "verdict", "analyst_note"])


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    con = connect()
    ledger = pd.read_csv(LEDGER)

    profile = load_profile(con)
    shape = load_hourly_shape(con)
    feats = build_features(profile, shape)

    print(f"resources {len(feats):,}  cost ${feats['cost'].sum():,.2f}")

    # --- Task 1 -----------------------------------------------------------
    print("\n[1] leakage matrix")
    leak = leakage_matrix(profile, ledger)
    leak.to_csv(REPORTS / "leakage_analysis.csv", index=False)
    worst = leak.groupby("feature")["max_auc"].max().sort_values(ascending=False)
    cv = leak[(leak["eval"] == "cv5") & leak["leaky"]]
    print(f"    {len(leak)} (rule, feature) pairs; "
          f"{int(leak['leaky'].sum())} at AUC >= 0.95")
    print(f"    features leaky against at least one rule: "
          f"{int((worst >= 0.95).sum())} / {len(worst)}")
    print(f"    of those, {len(cv)} pairs survive honest 5-fold CV "
          f"(>= 10 positives): {cv['feature'].nunique()} features across "
          f"{cv['rule_id'].nunique()} rules")
    best = (leak[leak["rule_id"] != "ANY"]
            .sort_values("max_auc", ascending=False)
            .groupby("rule_id")
            .first()[["feature", "max_auc", "n_rule_positives", "eval"]])
    print("    single best feature per rule:")
    print(best.sort_values("max_auc", ascending=False).to_string())

    # --- Task 2 -----------------------------------------------------------
    print("\n[2] clustering")
    clustered, diag, meta = run_clustering(feats)
    print(diag.round(4).to_string(index=False))
    print(f"    chosen k = {meta['k']}")
    print(f"    ARI cost-weighted vs unweighted k-means: "
          f"{meta['ari_costweighted_vs_unweighted']:.3f}")
    print(f"    ARI k-means vs GMM:                      {meta['ari_kmeans_vs_gmm']:.3f}")
    print(f"    ARI k-means vs HDBSCAN (subsample):      "
          f"{meta['ari_kmeans_vs_hdbscan_subsample']:.3f} "
          f"(hdbscan found {meta['hdbscan_k']} clusters, "
          f"{meta['hdbscan_noise_frac']:.1%} noise)")

    # --- Task 3 -----------------------------------------------------------
    flag = (ledger.groupby("resource_id")
            .agg(flagged=("rule_id", "nunique"),
                 rules=("rule_id", lambda s: "|".join(sorted(set(s)))),
                 recoverable=("recoverable_observed_usd", "sum")))
    prof = profile_clusters(clustered, flag)
    names = dict(zip(prof["cluster"], prof["name"]))
    clustered["cluster_name"] = clustered["cluster"].map(names)

    fl = flag.reindex(clustered["resource_id"]).fillna(0.0)
    clustered["rule_flagged"] = (fl["flagged"] > 0).to_numpy()
    clustered["rules_hit"] = fl["rules"].fillna("").to_numpy()
    clustered["recoverable_claimed_usd"] = fl["recoverable"].to_numpy()

    out_cols = (["resource_id", "service", "instance_type", "region", "lifecycle_class",
                 "cost", "alloc_cost", "demand_cost", "billed_hours", "wall_hours"]
                + CLUSTER_FEATURES
                + ["cluster", "cluster_name", "cluster_gmm", "cluster_kmeans_unweighted",
                   "rule_flagged", "rules_hit", "recoverable_claimed_usd"])
    clustered[out_cols].to_csv(REPORTS / "waste_clusters.csv", index=False)
    prof.to_csv(REPORTS / "cluster_profiles.csv", index=False)
    print("\n[3] cluster profiles")
    print(prof[["cluster", "name", "n_resources", "cost_usd", "pct_of_resource_cost",
                "pct_rule_flagged", "pct_cost_rule_flagged",
                "recoverable_claimed_usd"]].to_string(index=False))

    # --- Task 4 -----------------------------------------------------------
    # Waste-shaped: always-on, flat, no demand evidence - and cheap to be wrong
    # about only if the cluster is cheap, so restrict to material clusters.
    waste_clusters = prof.loc[prof["waste_shaped"], "cluster"].astype(int).tolist()
    print(f"\n[4] waste-shaped clusters: {waste_clusters}")
    missed = missed_waste(con, clustered, flag, waste_clusters)
    missed.to_csv(REPORTS / "missed_waste.csv", index=False)
    if missed.empty:
        print("    no unflagged resources in any waste-shaped cluster")
    else:
        print(missed[["resource_id", "service", "cost_usd", "verdict"]].to_string(index=False))
        print(f"\n    candidate cost in top {len(missed)}: ${missed['cost_usd'].sum():,.2f}")
        print(missed.groupby("verdict")["cost_usd"].agg(["size", "sum"]).round(2).to_string())

    # --- Task 5 -----------------------------------------------------------
    tot = float(clustered["cost"].sum())
    unflagged = float(clustered.loc[~clustered["rule_flagged"], "cost"].sum())
    rec = float(clustered["recoverable_claimed_usd"].sum())
    top_cl = int(prof.iloc[0]["cluster"])
    rec_top = float(clustered.loc[clustered["cluster"] == top_cl,
                                  "recoverable_claimed_usd"].sum())
    zero_rule = prof[prof["n_rule_flagged"] == 0]
    print("\n[5] did unsupervised discovery add anything?")
    print(f"    resource-attributed cost                 ${tot:,.2f}")
    print(f"    cost carried by resources no rule flagged ${unflagged:,.2f} "
          f"({100 * unflagged / tot:.1f}%)")
    print(f"    rules fire in {int((prof['n_rule_flagged'] > 0).sum())} of "
          f"{len(prof)} clusters")
    print(f"    share of all claimed recoverable landing in cluster {top_cl} "
          f"('{prof.iloc[0]['name']}'): {100 * rec_top / rec:.1f}%")
    print(f"    clusters with zero rule hits: {len(zero_rule)}, "
          f"${zero_rule['cost_usd'].sum():,.2f} "
          f"({100 * zero_rule['cost_usd'].sum() / tot:.1f}% of cost)")

    con.close()


if __name__ == "__main__":
    main()
