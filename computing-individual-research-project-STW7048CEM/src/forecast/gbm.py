"""Phase 4 - rung 8 (LightGBM, quantile objective) and split-conformal intervals.

Two things live here.

*The feature builder.*  ``build_design`` turns a univariate series into a direct
multi-step design matrix.  Each row is a pair ``(t, k)``: the features describe
everything known at the close of index ``t``, the target is ``y[t + k]``.  The
row is keyed by its target index, and the contract the leakage test enforces is
exactly one line long: **no feature on a row may depend on ``y`` at any index
above ``t``**.  Because the builder never sees the target column when it
computes features, and because every rolling statistic is taken from the slice
``y[:t + 1]``, that contract holds by construction - but it is asserted rather
than asserted-to, in ``evaluate.assert_no_leakage``.

*Split conformal.*  A point forecaster is calibrated on a block of history that
sits between the training data and the test block.  Absolute h-step residuals
collected on that block give a per-step radius, which is applied unchanged to
the test forecast.  Calibration targets are out of sample for the model that
produced them and are disjoint from the test window, so the coverage numbers
mean what they say.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Lags are "how many steps back from the close of the base index".  LAG 0 is the
# base observation itself, which is legitimate: the target sits k >= 1 ahead.
LAGS = (0, 1, 2, 3, 4, 5, 6, 7, 13, 14, 20, 21, 27, 28)
ROLL_WINDOWS = (3, 7, 14, 28, 56)
QUANTILES = (0.025, 0.1, 0.5, 0.9, 0.975)

LGB_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=15,
    min_child_samples=20,
    subsample=0.9,
    subsample_freq=1,
    colsample_bytree=0.9,
    verbose=-1,
    n_jobs=2,
)


def build_base_features(y: np.ndarray, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Features known at the close of each base index ``t``.

    Every column is a function of ``y[:t + 1]`` only.  Rolling statistics use
    pandas windows that terminate at ``t``, never at ``t + 1``.
    """
    s = pd.Series(np.asarray(y, dtype=float), index=index)
    f = pd.DataFrame(index=index)

    for lag in LAGS:
        f[f"lag_{lag}"] = s.shift(lag)
    for w in ROLL_WINDOWS:
        roll = s.rolling(w, min_periods=max(2, w // 2))
        f[f"rmean_{w}"] = roll.mean()
        f[f"rstd_{w}"] = roll.std()
        f[f"rmin_{w}"] = roll.min()
        f[f"rmax_{w}"] = roll.max()
    # Recent slope and level ratios: the series has a regime break, and these
    # let the tree express "the level has moved" without a trend extrapolation.
    f["slope_7"] = (s - s.shift(7)) / 7.0
    f["slope_28"] = (s - s.shift(28)) / 28.0
    f["ratio_7_28"] = f["rmean_7"] / f["rmean_28"].replace(0.0, np.nan)
    f["ratio_last_28"] = s / f["rmean_28"].replace(0.0, np.nan)
    f["base_dow"] = index.dayofweek
    return f


def _calendar(index: pd.DatetimeIndex, hourly: bool) -> pd.DataFrame:
    """Deterministic calendar facts about the *target* timestamp.

    These are known arbitrarily far in advance and are not leakage.
    """
    c = pd.DataFrame(index=index)
    c["dow"] = index.dayofweek
    c["is_weekend"] = (index.dayofweek >= 5).astype(int)
    c["dom"] = index.day
    c["month"] = index.month
    c["is_month_start"] = (index.day <= 3).astype(int)
    c["is_month_end"] = index.is_month_end.astype(int)
    if hourly:
        c["hour"] = index.hour
    return c


def build_design(
    y: np.ndarray,
    index: pd.DatetimeIndex,
    steps: range | tuple[int, ...],
    hourly: bool = False,
) -> pd.DataFrame:
    """Direct multi-step design matrix, one row per ``(base index, step)``.

    Columns ``_base_pos`` and ``_target_pos`` are bookkeeping, not features;
    ``_y`` is the target.  The harness slices on ``_target_pos`` so that a
    training set never contains a target at or after the forecast origin.
    """
    base = build_base_features(y, index)
    n = len(y)
    frames = []
    for k in steps:
        tgt_pos = np.arange(n) + k
        keep = tgt_pos < n
        blk = base.loc[keep].reset_index(drop=True).copy()
        tgt_idx = index[tgt_pos[keep]]
        cal = _calendar(tgt_idx, hourly).reset_index(drop=True)
        for col in cal.columns:
            blk[f"tgt_{col}"] = cal[col].to_numpy()
        blk["step"] = k
        blk["_base_pos"] = np.arange(n)[keep]
        blk["_target_pos"] = tgt_pos[keep]
        blk["_y"] = np.asarray(y, dtype=float)[tgt_pos[keep]]
        frames.append(blk)
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["_target_pos", "step"], ignore_index=True)


FEATURE_EXCLUDE = ("_y", "_base_pos", "_target_pos")


def feature_columns(design: pd.DataFrame) -> list[str]:
    return [c for c in design.columns if c not in FEATURE_EXCLUDE]


@dataclass
class QuantileGBM:
    """LightGBM trained once per quantile, pooled across forecast steps.

    Pooling steps into one model with ``step`` as a feature, rather than fitting
    thirty separate models, keeps the training set large enough to matter on a
    506-point series.  It is still a *direct* strategy: nothing is fed back.
    """

    quantiles: tuple[float, ...] = QUANTILES
    params: dict | None = None

    def __post_init__(self) -> None:
        self.models_: dict[float, object] = {}
        self.cols_: list[str] = []

    def fit(self, design: pd.DataFrame, origin_pos: int) -> "QuantileGBM":
        """Fit on rows whose target lands strictly before ``origin_pos``."""
        from lightgbm import LGBMRegressor

        train = design[design["_target_pos"] < origin_pos]
        self.cols_ = feature_columns(design)
        X, yy = train[self.cols_], train["_y"]
        params = dict(LGB_PARAMS)
        if self.params:
            params.update(self.params)
        for q in self.quantiles:
            m = LGBMRegressor(objective="quantile", alpha=q, **params)
            m.fit(X, yy)
            self.models_[q] = m
        return self

    def predict(self, design: pd.DataFrame, origin_pos: int, h: int) -> dict[float, np.ndarray]:
        """Forecast steps 1..h from base index ``origin_pos - 1``."""
        base = origin_pos - 1
        rows = design[(design["_base_pos"] == base) & (design["step"] <= h)]
        rows = rows.sort_values("step")
        if len(rows) != h:
            raise ValueError(f"expected {h} design rows at base {base}, got {len(rows)}")
        X = rows[self.cols_]
        return {q: np.asarray(m.predict(X), dtype=float) for q, m in self.models_.items()}


def pinball_loss(y_true: np.ndarray, y_pred: np.ndarray, q: float) -> float:
    """Quantile (pinball) loss at level ``q``, averaged over the window."""
    d = np.asarray(y_true, float) - np.asarray(y_pred, float)
    return float(np.mean(np.maximum(q * d, (q - 1) * d)))


def coverage(y_true: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> float:
    """Empirical fraction of observations inside the interval."""
    y_true = np.asarray(y_true, float)
    return float(np.mean((y_true >= np.asarray(lo, float)) & (y_true <= np.asarray(hi, float))))


def conformal_radii(
    y: np.ndarray,
    origin_pos: int,
    forecaster,
    h: int,
    alphas: tuple[float, ...] = (0.2, 0.05),
    n_cal: int = 30,
    cal_stride: int = 3,
) -> dict[float, np.ndarray]:
    """Split-conformal radius per step, from a calibration block before the origin.

    The calibration sub-origins run backwards from ``origin_pos - h`` so that
    every calibration target is strictly earlier than the test block, and every
    calibration forecast is made by a model that saw only data before its own
    sub-origin.  The returned radius for step k is the
    ``ceil((n+1)(1-alpha))/n`` empirical quantile of the absolute residuals at
    that step, which is the finite-sample-valid split-conformal quantile.
    """
    sub_origins = [origin_pos - h - i * cal_stride for i in range(n_cal)]
    sub_origins = [s for s in sub_origins if s - 30 >= 1]
    if len(sub_origins) < 5:
        return {a: np.full(h, np.nan) for a in alphas}

    resid = np.full((len(sub_origins), h), np.nan)
    for i, s in enumerate(sub_origins):
        pred = forecaster(y[:s], h)
        resid[i] = np.abs(y[s : s + h] - pred)

    out: dict[float, np.ndarray] = {}
    n = resid.shape[0]
    for a in alphas:
        level = min(1.0, np.ceil((n + 1) * (1 - a)) / n)
        out[a] = np.nanquantile(resid, level, axis=0)
    return out


def main() -> None:
    """Smoke test rung 8 and the conformal wrapper on the real daily total."""
    import time

    from src.forecast.baselines import naive
    from src.forecast.dataset import load_daily

    daily = load_daily()
    y = daily["TOTAL"].to_numpy()
    idx = daily.index
    h, origin = 30, len(y) - 30

    t0 = time.time()
    design = build_design(y, idx, steps=range(1, h + 1))
    print(f"design {design.shape} built in {time.time() - t0:.2f}s")
    print(f"features ({len(feature_columns(design))}): {feature_columns(design)[:8]} ...")

    t0 = time.time()
    gbm = QuantileGBM().fit(design, origin)
    preds = gbm.predict(design, origin, h)
    print(f"fit+predict {time.time() - t0:.2f}s")

    actual = y[origin : origin + h]
    print(f"  gbm q50 mae   {np.mean(np.abs(preds[0.5] - actual)):.3f}")
    print(f"  naive   mae   {np.mean(np.abs(naive(y[:origin], h) - actual)):.3f}")
    print(f"  pinball q10   {pinball_loss(actual, preds[0.1], 0.1):.4f}")
    print(f"  cov 80        {coverage(actual, preds[0.1], preds[0.9]):.3f}")
    print(f"  cov 95        {coverage(actual, preds[0.025], preds[0.975]):.3f}")

    t0 = time.time()
    rad = conformal_radii(y, origin, naive, h)
    lo80, hi80 = naive(y[:origin], h) - rad[0.2], naive(y[:origin], h) + rad[0.2]
    print(f"  conformal({time.time() - t0:.2f}s) naive cov80 {coverage(actual, lo80, hi80):.3f} "
          f"mean radius {np.nanmean(rad[0.2]):.2f}")


if __name__ == "__main__":
    main()
