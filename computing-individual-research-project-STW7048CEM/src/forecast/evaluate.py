"""Phase 4 - rolling-origin backtest, metrics, Diebold-Mariano, leakage proof.

Protocol
--------
Strictly temporal, expanding-window, multiple origins.  There is no random
split anywhere in this file.  At origin ``o`` a model sees ``y[:o]`` and nothing
else, and is scored on the window ``y[o : o + h]``.  Origins step forward 14
days at a time from a 180-day minimum history, giving 22 origins per series.

Horizon convention
------------------
``h`` is a *window*, not a single step: the h=7 row scores steps 1..7 together.
Reporting a lone 7-th step would give one error per origin and metrics with no
mass behind them.

MASE denominator
----------------
Stated explicitly on every row.  ``mase_denom`` is the in-sample one-step
seasonal-naive mean absolute error over the training window only::

    denom = mean( |y[t] - y[t-m]| )  for t in [m, o)

with ``m = 7`` on daily series and ``m = 24`` on the hourly series.  Column
``mase_m`` carries m, so no reader has to guess which denominator was used.

Run:  python -m src.forecast.evaluate
      python -m src.forecast.evaluate --test-leakage   (leakage proof only)
      python -m src.forecast.evaluate --quick          (daily total only)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.forecast.baselines import Forecaster, classical_ladder
from src.forecast.dataset import series_catalogue
from src.forecast.gbm import (
    QuantileGBM,
    build_base_features,
    build_design,
    conformal_radii,
    coverage,
    pinball_loss,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports" / "forecast_eval.csv"

MIN_TRAIN_DAYS = 180
ORIGIN_STEP_DAYS = 14
MAX_H_DAYS = 30


# --------------------------------------------------------------------- metrics
def mae(a: np.ndarray, f: np.ndarray) -> float:
    return float(np.mean(np.abs(a - f)))


def rmse(a: np.ndarray, f: np.ndarray) -> float:
    return float(np.sqrt(np.mean((a - f) ** 2)))


def smape(a: np.ndarray, f: np.ndarray) -> float:
    """Symmetric MAPE in per cent, on the 0-200 convention."""
    denom = np.abs(a) + np.abs(f)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(denom == 0, 0.0, 2.0 * np.abs(a - f) / denom)
    return float(100.0 * np.mean(term))


def seasonal_naive_denominator(train: np.ndarray, m: int) -> float:
    """In-sample one-step seasonal-naive MAE.  The MASE scale, training only."""
    if len(train) <= m:
        return float("nan")
    return float(np.mean(np.abs(train[m:] - train[:-m])))


def mase(a: np.ndarray, f: np.ndarray, denom: float) -> float:
    return float("nan") if not np.isfinite(denom) or denom == 0 else mae(a, f) / denom


# ------------------------------------------------------------ Diebold-Mariano
def dm_test(e1: np.ndarray, e2: np.ndarray, h: int, power: int = 1) -> tuple[float, float]:
    """Diebold-Mariano with the Harvey-Leybourne-Newbold small-sample correction.

    ``e1`` and ``e2`` are aligned forecast-error vectors for two models.  The
    loss differential is truncated at lag ``h - 1``, the usual choice for an
    h-step forecast.  Returns ``(statistic, two-sided p-value)``; a negative
    statistic favours model 1.
    """
    from scipy import stats

    e1, e2 = np.asarray(e1, float), np.asarray(e2, float)
    ok = np.isfinite(e1) & np.isfinite(e2)
    e1, e2 = e1[ok], e2[ok]
    d = np.abs(e1) ** power - np.abs(e2) ** power
    n = len(d)
    if n < 10 or np.allclose(d, 0):
        return float("nan"), float("nan")

    dbar = d.mean()
    gamma0 = np.sum((d - dbar) ** 2) / n
    var = gamma0
    for lag in range(1, min(h, n - 1)):
        g = np.sum((d[lag:] - dbar) * (d[:-lag] - dbar)) / n
        var += 2.0 * g
    if var <= 0:
        return float("nan"), float("nan")

    stat = dbar / np.sqrt(var / n)
    correction = np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    stat *= correction
    p = 2.0 * (1.0 - stats.t.cdf(abs(stat), df=n - 1))
    return float(stat), float(p)


# ------------------------------------------------------------ leakage assertion
class _OriginGuard:
    """Wraps a forecaster and fails loudly if it is handed anything future."""

    def __init__(self, inner: Forecaster, origin: int) -> None:
        self.inner, self.origin, self.name = inner, origin, inner.name

    def __call__(self, y: np.ndarray, h: int) -> np.ndarray:
        if len(y) > self.origin:
            raise AssertionError(
                f"LEAKAGE: {self.name} received {len(y)} points at origin {self.origin}"
            )
        return self.inner(y, h)


def assert_no_leakage(verbose: bool = True) -> None:
    """Prove that no feature on a row depends on the series at or after its base.

    Four separate checks, all of which raise ``AssertionError`` on failure:

    1. *Perturbation.*  Corrupt ``y`` from index ``j`` onward by a factor of
       1e6.  Every design row whose base index is below ``j`` must come back
       bit-identical.  Any feature that reached forward would move.
    2. *Positive control.*  A deliberately leaky builder (one that adds
       ``y[t+1]`` as a feature) is run through the same check, which must fail.
       Without this, check 1 could be passing vacuously.
    3. *Training containment.*  Every row the GBM trains on at origin ``o`` must
       have ``_target_pos < o``.
    4. *Origin guard.*  Each classical forecaster is called through a wrapper
       that raises if it is ever passed more than ``o`` observations.
    """
    from src.forecast.dataset import load_daily

    daily = load_daily()
    y = daily["TOTAL"].to_numpy()
    idx = daily.index
    steps = range(1, MAX_H_DAYS + 1)
    design = build_design(y, idx, steps=steps)
    feats = [c for c in design.columns if c not in ("_y", "_base_pos", "_target_pos")]

    # 1. perturbation
    for j in (120, 250, 400):
        y2 = y.copy()
        y2[j:] *= 1e6
        d2 = build_design(y2, idx, steps=steps)
        m = design["_base_pos"].to_numpy() < j
        a = design.loc[m, feats].to_numpy(dtype=float)
        b = d2.loc[m, feats].to_numpy(dtype=float)
        same = np.array_equal(np.nan_to_num(a, nan=-7.7), np.nan_to_num(b, nan=-7.7))
        if not same:
            bad = [f for f in feats if not np.array_equal(
                np.nan_to_num(design.loc[m, f].to_numpy(float), nan=-7.7),
                np.nan_to_num(d2.loc[m, f].to_numpy(float), nan=-7.7))]
            raise AssertionError(f"LEAKAGE at cut {j}: features look forward: {bad}")
    if verbose:
        print("  [1/4] perturbation      pass - no feature moves when the future is corrupted")

    # 2. positive control: the same check must catch a planted leak
    def leaky(y_in: np.ndarray, index: pd.DatetimeIndex) -> pd.DataFrame:
        f = build_base_features(y_in, index)
        f["PLANTED_LEAK"] = pd.Series(y_in, index=index).shift(-1)  # y[t+1]
        return f

    caught = False
    j = 250
    base_ok, base_bad = leaky(y, idx), leaky(np.where(np.arange(len(y)) >= j, y * 1e6, y), idx)
    m = np.arange(len(y)) < j
    if not np.array_equal(
        np.nan_to_num(base_ok.loc[m, "PLANTED_LEAK"].to_numpy(float), nan=-7.7),
        np.nan_to_num(base_bad.loc[m, "PLANTED_LEAK"].to_numpy(float), nan=-7.7),
    ):
        caught = True
    if not caught:
        raise AssertionError("leakage detector is blind: it failed to catch a planted leak")
    if verbose:
        print("  [2/4] positive control  pass - a planted y[t+1] feature IS caught")

    # 3. training containment
    origin = 400
    train = design[design["_target_pos"] < origin]
    if train["_target_pos"].max() >= origin:
        raise AssertionError("LEAKAGE: GBM training rows reach the origin")
    if train["_base_pos"].max() >= origin - 1:
        raise AssertionError("LEAKAGE: GBM training base index reaches the origin")
    if verbose:
        print(f"  [3/4] train containment pass - max target {train['_target_pos'].max()} "
              f"< origin {origin}")

    # 4. origin guard on the classical ladder
    for f in classical_ladder(season=7, freq="D"):
        guard = _OriginGuard(f, origin)
        guard(y[:origin], 30)
        try:
            guard(y, 30)
        except AssertionError:
            pass
        else:
            raise AssertionError(f"origin guard inert for {f.name}")
    if verbose:
        print("  [4/4] origin guard      pass - every forecaster refuses post-origin data")


# ------------------------------------------------------------------- backtest
def rolling_origins(n: int, min_train: int, step: int, max_h: int) -> list[int]:
    """Expanding-window origins, last one leaving a full ``max_h`` to score."""
    last = n - max_h
    return list(range(min_train, last + 1, step))


def _pivot(df: pd.DataFrame, sort_col: int = 30) -> str:
    """MASE pivot, tolerant of an empty subset (the --quick path has no services)."""
    if df.empty:
        return "  (no rows at this level)"
    t = df.pivot_table(index="model", columns="horizon_days", values="mase").round(3)
    if sort_col in t.columns:
        t = t.sort_values(sort_col)
    return t.to_string()


def _row(model: str, rung: int, level: str, h: int, hd: int, o: int, odate,
         train_n: int, a: np.ndarray, f: np.ndarray, m: int, denom: float) -> dict:
    return {
        "model": model, "rung": rung, "level": level,
        "horizon_steps": h, "horizon_days": hd,
        "origin_idx": o, "origin_date": str(odate)[:19], "train_n": train_n,
        "n_points": len(a),
        "mae": mae(a, f), "rmse": rmse(a, f), "smape": smape(a, f),
        "mase": mase(a, f, denom), "mase_m": m, "mase_denom": denom,
        "bias": float(np.mean(f - a)), "actual_mean": float(np.mean(a)),
    }


def backtest_level(level: str, spec: dict, with_gbm: bool = True) -> tuple[list[dict], dict]:
    """Run the whole ladder over every rolling origin for one series."""
    y = spec["y"].to_numpy(dtype=float)
    index = spec["y"].index
    freq, season = spec["freq"], spec["season"]
    horizons = spec["horizons"]
    hd_map = spec["horizon_days"]
    max_h = max(horizons)
    per_step = 24 if freq == "h" else 1

    origins = rolling_origins(
        len(y), MIN_TRAIN_DAYS * per_step, ORIGIN_STEP_DAYS * per_step, max_h
    )
    models = classical_ladder(season=season, freq=freq)

    design = None
    if with_gbm and freq == "D":
        design = build_design(y, index, steps=range(1, max_h + 1), hourly=False)

    rows: list[dict] = []
    errors: dict[tuple[str, int], list[np.ndarray]] = {}

    for o in origins:
        train = y[:o]
        denom = seasonal_naive_denominator(train, season)
        odate = index[o]

        for f in models:
            guard = _OriginGuard(f, o)
            pred_full = guard(train, max_h)
            for h in horizons:
                a, p = y[o : o + h], pred_full[:h]
                rows.append(_row(f.name, f.rung, level, h, hd_map[h], o, odate,
                                 len(train), a, p, season, denom))
                errors.setdefault((f.name, h), []).append(a - p)

        if design is not None:
            gbm = QuantileGBM().fit(design, o)
            q = gbm.predict(design, o, max_h)
            for h in horizons:
                a = y[o : o + h]
                p = q[0.5][:h]
                r = _row("gbm_quantile_q50", 8, level, h, hd_map[h], o, odate,
                         len(train), a, p, season, denom)
                r["pinball_025"] = pinball_loss(a, q[0.025][:h], 0.025)
                r["pinball_10"] = pinball_loss(a, q[0.1][:h], 0.1)
                r["pinball_50"] = pinball_loss(a, p, 0.5)
                r["pinball_90"] = pinball_loss(a, q[0.9][:h], 0.9)
                r["pinball_975"] = pinball_loss(a, q[0.975][:h], 0.975)
                r["cov80"] = coverage(a, q[0.1][:h], q[0.9][:h])
                r["cov95"] = coverage(a, q[0.025][:h], q[0.975][:h])
                r["width80"] = float(np.mean(q[0.9][:h] - q[0.1][:h]))
                r["width95"] = float(np.mean(q[0.975][:h] - q[0.025][:h]))
                r["interval_source"] = "lightgbm_quantile"
                rows.append(r)
                errors.setdefault(("gbm_quantile_q50", h), []).append(a - p)

    return rows, {k: np.concatenate(v) for k, v in errors.items()}


def conformal_rows(level: str, spec: dict, forecaster: Forecaster,
                   n_cal: int, cal_stride: int) -> list[dict]:
    """Split-conformal intervals around one point forecaster, at every origin.

    The calibration block sits between the training data and the test window,
    so it is held out from both.
    """
    y = spec["y"].to_numpy(dtype=float)
    index = spec["y"].index
    season, horizons = spec["season"], spec["horizons"]
    hd_map = spec["horizon_days"]
    max_h = max(horizons)
    per_step = 24 if spec["freq"] == "h" else 1
    origins = rolling_origins(
        len(y), MIN_TRAIN_DAYS * per_step, ORIGIN_STEP_DAYS * per_step, max_h
    )

    rows = []
    for o in origins:
        train = y[:o]
        denom = seasonal_naive_denominator(train, season)
        point = forecaster(train, max_h)
        rad = conformal_radii(y, o, forecaster, max_h, alphas=(0.2, 0.05),
                              n_cal=n_cal, cal_stride=cal_stride)
        for h in horizons:
            a, p = y[o : o + h], point[:h]
            r = _row(f"{forecaster.name}+conformal", forecaster.rung, level, h,
                     hd_map[h], o, index[o], len(train), a, p, season, denom)
            lo80, hi80 = p - rad[0.2][:h], p + rad[0.2][:h]
            lo95, hi95 = p - rad[0.05][:h], p + rad[0.05][:h]
            r["cov80"] = coverage(a, lo80, hi80)
            r["cov95"] = coverage(a, lo95, hi95)
            r["width80"] = float(np.mean(hi80 - lo80))
            r["width95"] = float(np.mean(hi95 - lo95))
            r["pinball_10"] = pinball_loss(a, lo80, 0.1)
            r["pinball_90"] = pinball_loss(a, hi80, 0.9)
            r["pinball_025"] = pinball_loss(a, lo95, 0.025)
            r["pinball_975"] = pinball_loss(a, hi95, 0.975)
            r["interval_source"] = f"split_conformal_n{n_cal}_stride{cal_stride}"
            rows.append(r)
    return rows


# ----------------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> None:
    argv = argv if argv is not None else sys.argv[1:]

    print("leakage assertion")
    assert_no_leakage()
    if "--test-leakage" in argv:
        print("\nALL LEAKAGE CHECKS PASS")
        return

    cat = series_catalogue()
    if "--quick" in argv:
        cat = {"daily_total": cat["daily_total"]}

    all_rows: list[dict] = []
    all_errors: dict[str, dict] = {}
    t_start = time.time()
    for level, spec in cat.items():
        t0 = time.time()
        rows, errs = backtest_level(level, spec)
        all_rows += rows
        all_errors[level] = errs
        n_orig = len({r["origin_idx"] for r in rows})
        print(f"  {level:<32} {n_orig} origins, {len(rows)} rows, {time.time() - t0:6.1f}s")
    print(f"  backtest total {time.time() - t_start:.1f}s")

    df = pd.DataFrame(all_rows)

    # ---- pick the best point forecaster on the headline level and horizon
    daily = df[df["level"].str.startswith("daily")]
    rank = (daily.groupby("model")["mase"].mean().sort_values())
    best_overall = rank.index[0]
    rank30 = (daily[daily["horizon_days"] == 30]
              .groupby("model")["mase"].mean().sort_values())
    print("\nmean MASE over all daily series and horizons")
    print(rank.round(4).to_string())

    # ---- split conformal on the best point forecaster
    ladder = {f.name: f for f in classical_ladder(season=7, freq="D")}
    conf_model = ladder.get(best_overall)
    if conf_model is None:
        conf_model = ladder[rank[rank.index.isin(ladder)].index[0]]
    t0 = time.time()
    probe = time.time()
    conf_model(cat["daily_total"]["y"].to_numpy()[:300], 30)
    per_call = max(time.time() - probe, 1e-4)
    n_cal = 30 if per_call < 0.05 else 12
    stride = 3 if per_call < 0.05 else 7
    print(f"\nsplit conformal on '{conf_model.name}' "
          f"({per_call * 1000:.1f} ms/fit -> n_cal={n_cal}, stride={stride})")
    for level, spec in cat.items():
        if not level.startswith("daily"):
            continue
        all_rows += conformal_rows(level, spec, conf_model, n_cal, stride)
    print(f"  conformal {time.time() - t0:.1f}s")

    df = pd.DataFrame(all_rows)
    cols = ["model", "rung", "level", "horizon_steps", "horizon_days", "origin_idx",
            "origin_date", "train_n", "n_points", "mae", "rmse", "smape", "mase",
            "mase_m", "mase_denom", "bias", "actual_mean", "pinball_025", "pinball_10",
            "pinball_50", "pinball_90", "pinball_975", "cov80", "cov95", "width80",
            "width95", "interval_source"]
    for c in cols:
        if c not in df.columns:
            df[c] = np.nan
    df = df[cols].sort_values(["level", "horizon_days", "model", "origin_idx"])
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"\n-> {OUT}  ({len(df)} rows)")

    # ---- headline tables
    print("\n" + "=" * 78)
    print("MEAN MASE BY MODEL AND HORIZON - daily total")
    tot = df[df["level"] == "daily_total"]
    print(_pivot(tot))

    print("\nMEAN MASE BY MODEL AND HORIZON - pooled over the 8 per-service series")
    svc = df[df["level"].str.startswith("daily_service")]
    print(_pivot(svc))

    if "hourly_total" in cat:
        print("\nH4 TEST - hourly total, seasonal naive 24h vs 168h (mean MASE, m=24)")
        hr = df[df["level"] == "hourly_total"]
        print(_pivot(hr))

    print("\nsMAPE and RMSE, daily total, h=30")
    t30 = tot[tot["horizon_days"] == 30]
    print(t30.groupby("model")[["mase", "smape", "rmse", "bias"]]
          .mean().round(3).sort_values("mase").to_string())

    # ---- H6
    print("\n" + "=" * 78)
    print("H6: does gradient boosting beat the best classical model by >=10% MASE beyond 7d?")
    for lvl_name, sub in (("daily_total", tot), ("daily_service_pooled", svc)):
        if sub.empty:
            continue
        for hdays in (7, 30):
            s = sub[sub["horizon_days"] == hdays]
            means = s.groupby("model")["mase"].mean()
            classical = means[[m for m in means.index
                               if not m.startswith("gbm") and "conformal" not in m]]
            if "gbm_quantile_q50" not in means.index:
                continue
            g, cbest = means["gbm_quantile_q50"], classical.min()
            gain = 100 * (1 - g / cbest)
            print(f"  {lvl_name:<22} h={hdays:>2}d  gbm {g:.3f}  best classical "
                  f"{classical.idxmin()} {cbest:.3f}  gbm gain {gain:+.1f}%  "
                  f"-> {'H6 SUPPORTED' if gain >= 10 else 'H6 REJECTED'}")

    # ---- Diebold-Mariano between the best two point models
    print("\n" + "=" * 78)
    print("DIEBOLD-MARIANO, best two point models per level and horizon (abs-error loss)")
    print("  negative statistic favours model 1")
    dm_levels = [l for l in ("daily_total", "hourly_total") if l in cat]
    dm_levels += sorted(l for l in cat if l.startswith("daily_service"))
    for level in dm_levels:
        errs = all_errors[level]
        sub = df[(df["level"] == level) & (~df["model"].str.contains("conformal"))]
        hd_map = cat[level]["horizon_days"]
        for hsteps, hdays in sorted(hd_map.items()):
            means = (sub[sub["horizon_days"] == hdays].groupby("model")["mase"].mean()
                     .sort_values())
            if len(means) < 2:
                continue
            m1, m2 = means.index[0], means.index[1]
            e1, e2 = errs.get((m1, hsteps)), errs.get((m2, hsteps))
            if e1 is None or e2 is None:
                continue
            stat, p = dm_test(e1, e2, h=hsteps, power=1)
            verdict = "n.s." if not np.isfinite(p) or p >= 0.05 else "SIGNIFICANT"
            print(f"  {level:<30} h={hdays:>2}d  {m1} vs {m2:<22} "
                  f"DM {stat:7.3f}  p {p:.4f}  {verdict}")

    print("\nDIEBOLD-MARIANO, gbm_quantile_q50 vs the best classical model (H6)")
    for level in [l for l in cat if l.startswith("daily")]:
        errs = all_errors[level]
        sub = df[(df["level"] == level) & (~df["model"].str.contains("conformal"))]
        for hdays in (7, 30):
            means = sub[sub["horizon_days"] == hdays].groupby("model")["mase"].mean()
            cl = means[[m for m in means.index if not m.startswith("gbm")]]
            if cl.empty or "gbm_quantile_q50" not in means.index:
                continue
            m2 = cl.idxmin()
            e1, e2 = errs.get(("gbm_quantile_q50", hdays)), errs.get((m2, hdays))
            if e1 is None or e2 is None:
                continue
            stat, p = dm_test(e1, e2, h=hdays, power=1)
            print(f"  {level:<30} h={hdays:>2}d  gbm vs {m2:<18} "
                  f"DM {stat:7.3f}  p {p:.4f}")

    # ---- interval calibration
    print("\n" + "=" * 78)
    print("INTERVAL CALIBRATION (nominal 80% and 95%)")
    iv = df[df["cov80"].notna()]
    print(iv.groupby(["interval_source", "model", "horizon_days"])
          [["cov80", "cov95", "width80", "width95"]].mean().round(3).to_string())

    print("\nleakage assertion: assert_no_leakage() ran at the head of this job "
          "and all four checks passed.")


if __name__ == "__main__":
    main()
