"""Phase 4 - the classical rungs of the baseline ladder (models 1-7).

Every forecaster has the same shape::

    f(y: np.ndarray, h: int) -> np.ndarray of length h

``y`` is the training history and nothing else.  The harness never hands a
forecaster an index, a future covariate or a test value, which is what makes the
leakage assertion in ``evaluate`` able to prove anything: there is simply no
channel through which a future observation could arrive.

The ladder is deliberately ordered by cost, not by expectation.  On a series
this flat the cheap rungs are live contenders, and the thesis reports it if they
win.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Callable

import numpy as np

warnings.filterwarnings("ignore")
warnings.simplefilter("ignore")


@dataclass(frozen=True)
class Forecaster:
    """A named point forecaster plus the rung it occupies on the ladder."""

    name: str
    rung: int
    fn: Callable[[np.ndarray, int], np.ndarray]

    def __call__(self, y: np.ndarray, h: int) -> np.ndarray:
        out = np.asarray(self.fn(np.asarray(y, dtype=float), int(h)), dtype=float)
        if out.shape != (h,):
            raise ValueError(f"{self.name} returned {out.shape}, expected ({h},)")
        return np.nan_to_num(out, nan=float(y[-1]), posinf=float(y[-1]), neginf=float(y[-1]))


# --------------------------------------------------------------------------- 1
def naive(y: np.ndarray, h: int) -> np.ndarray:
    """Random walk: carry the last observation forward."""
    return np.full(h, y[-1])


# --------------------------------------------------------------------------- 2
def seasonal_naive(y: np.ndarray, h: int, m: int) -> np.ndarray:
    """Repeat the last complete season of length ``m``."""
    if len(y) < m:
        return naive(y, h)
    season = y[-m:]
    return season[np.arange(h) % m]


# --------------------------------------------------------------------------- 3
def drift(y: np.ndarray, h: int) -> np.ndarray:
    """Random walk with drift: extend the line through the first and last point.

    This rung matters here because production spend contracted about 31 per cent
    across the window, so a level-only forecaster is structurally biased high.
    """
    n = len(y)
    if n < 2:
        return naive(y, h)
    slope = (y[-1] - y[0]) / (n - 1)
    return y[-1] + slope * np.arange(1, h + 1)


def drift_window(y: np.ndarray, h: int, window: int) -> np.ndarray:
    """Drift estimated from the last ``window`` points only.

    The whole-history drift of a series with a late regime break under-reacts;
    a windowed slope is the fairer classical answer to the same problem.
    """
    n = len(y)
    if n < 2:
        return naive(y, h)
    w = min(window, n)
    seg = y[-w:]
    slope = (seg[-1] - seg[0]) / (w - 1) if w > 1 else 0.0
    return y[-1] + slope * np.arange(1, h + 1)


# --------------------------------------------------------------------------- 4
def rolling_mean(y: np.ndarray, h: int, window: int) -> np.ndarray:
    """Flat forecast at the mean of the last ``window`` observations."""
    w = min(window, len(y))
    return np.full(h, float(np.mean(y[-w:])))


# --------------------------------------------------------------------------- 5
def ets(y: np.ndarray, h: int, season: int | None = None, damped: bool = True) -> np.ndarray:
    """Exponential smoothing with additive error and (optionally damped) trend.

    Falls back to the naive forecast if the optimiser fails, which happens on
    short training windows for the smaller services.
    """
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    need = 2 * season + 10 if season else 12
    if len(y) < need:
        return naive(y, h)
    try:
        model = ETSModel(
            np.asarray(y, dtype=float),
            error="add",
            trend="add",
            damped_trend=damped,
            seasonal="add" if season else None,
            seasonal_periods=season,
        )
        return np.asarray(model.fit(disp=False).forecast(h), dtype=float)
    except Exception:
        return naive(y, h)


# --------------------------------------------------------------------------- 6
# Candidate orders for the auto-ARIMA search.  Kept to a short, defensible list
# rather than a full stepwise walk: the harness refits at every rolling origin
# for every series, so an exhaustive search would dominate the run time without
# changing the conclusion.  Selection is by AICc on the training window only.
_ARIMA_CANDIDATES: tuple[tuple[tuple[int, int, int], tuple[int, int, int, int] | None, str], ...] = (
    ((0, 1, 1), None, "n"),
    ((1, 1, 0), None, "n"),
    ((1, 1, 1), None, "n"),
    ((2, 1, 2), None, "n"),
    ((0, 1, 1), None, "t"),   # ARIMA(0,1,1) with drift
    ((1, 1, 1), None, "t"),
    ((1, 0, 0), None, "c"),
    ((2, 0, 1), None, "c"),
)

_ARIMA_SEASONAL: tuple[tuple[tuple[int, int, int], tuple[int, int, int, int], str], ...] = (
    ((0, 1, 1), (0, 1, 1, 7), "n"),
    ((1, 1, 1), (1, 0, 0, 7), "n"),
    ((0, 1, 1), (1, 0, 1, 7), "n"),
)


def _aicc(res, n: int) -> float:
    k = len(res.params)
    if n - k - 1 <= 0:
        return float("inf")
    return float(res.aic + (2 * k * (k + 1)) / (n - k - 1))


def auto_arima(y: np.ndarray, h: int, seasonal: bool = False) -> np.ndarray:
    """Small-grid auto-(S)ARIMA selected by AICc, refit at every origin.

    ``seasonal=True`` adds a weekly seasonal block.  Everything the selection
    sees comes from the training window, so the order choice cannot leak.
    """
    from statsmodels.tsa.statespace.sarimax import SARIMAX

    if len(y) < 30:
        return naive(y, h)
    grid = list(_ARIMA_CANDIDATES)
    if seasonal and len(y) >= 60:
        grid += list(_ARIMA_SEASONAL)

    best, best_score = None, float("inf")
    for order, sorder, trend in grid:
        try:
            res = SARIMAX(
                np.asarray(y, dtype=float),
                order=order,
                seasonal_order=sorder or (0, 0, 0, 0),
                trend=trend,
                enforce_stationarity=False,
                enforce_invertibility=False,
            ).fit(disp=False, maxiter=100)
            score = _aicc(res, len(y))
            if np.isfinite(score) and score < best_score:
                best, best_score = res, score
        except Exception:
            continue

    if best is None:
        return naive(y, h)
    try:
        return np.asarray(best.forecast(h), dtype=float)
    except Exception:
        return naive(y, h)


# --------------------------------------------------------------------------- 7
def theta(y: np.ndarray, h: int, season: int | None = None) -> np.ndarray:
    """The Theta method (Assimakopoulos and Nikolopoulos), via statsmodels.

    Deseasonalisation is switched off when ``season`` is None; on the daily
    series the measured day-of-week amplitude is about 3 per cent, so the
    seasonal variant is offered but not assumed.
    """
    from statsmodels.tsa.forecasting.theta import ThetaModel

    if len(y) < 12:
        return naive(y, h)
    try:
        model = ThetaModel(
            np.asarray(y, dtype=float),
            period=season or 1,
            deseasonalize=bool(season),
            use_test=False,
        )
        return np.asarray(model.fit().forecast(h), dtype=float)
    except Exception:
        return naive(y, h)


def classical_ladder(season: int, freq: str) -> list[Forecaster]:
    """The seven classical rungs, parameterised for a daily or hourly series.

    ``season`` is 7 for daily and 24 for hourly.  The hourly level also gets the
    168-hour rung, which is the direct test of H4.
    """
    hourly = freq == "h"
    long_season = 168 if hourly else 28
    mean_window = 168 if hourly else 28

    rungs: list[Forecaster] = [
        Forecaster("naive", 1, naive),
        Forecaster(
            f"seasonal_naive_{season}{'h' if hourly else 'd'}",
            2,
            lambda y, h, m=season: seasonal_naive(y, h, m),
        ),
        Forecaster(
            f"seasonal_naive_{long_season}{'h' if hourly else 'd'}",
            2,
            lambda y, h, m=long_season: seasonal_naive(y, h, m),
        ),
        Forecaster("drift", 3, drift),
        Forecaster(
            f"drift_w{long_season}",
            3,
            lambda y, h, w=long_season: drift_window(y, h, w),
        ),
        Forecaster(
            f"rolling_mean_{mean_window}",
            4,
            lambda y, h, w=mean_window: rolling_mean(y, h, w),
        ),
    ]
    if hourly:
        # ETS / SARIMA / Theta with a 24-or-168 seasonal block on 10k+ points is
        # not tractable at every rolling origin, and the hourly level exists
        # only to settle H4.  The classical rungs above are the honest scope.
        return rungs

    rungs += [
        Forecaster("ets_damped", 5, lambda y, h: ets(y, h, season=None, damped=True)),
        Forecaster("ets_seasonal7", 5, lambda y, h: ets(y, h, season=7, damped=True)),
        Forecaster("auto_arima", 6, lambda y, h: auto_arima(y, h, seasonal=False)),
        Forecaster("auto_sarima7", 6, lambda y, h: auto_arima(y, h, seasonal=True)),
        Forecaster("theta", 7, lambda y, h: theta(y, h, season=None)),
        Forecaster("theta_seasonal7", 7, lambda y, h: theta(y, h, season=7)),
    ]
    return rungs


def main() -> None:
    """Smoke test: fit every rung once on the real daily total."""
    import time

    from src.forecast.dataset import load_daily

    y = load_daily()["TOTAL"].to_numpy()
    train, h = y[:-30], 30
    print(f"train {len(train)} days, forecasting {h}")
    for f in classical_ladder(season=7, freq="D"):
        t0 = time.time()
        p = f(train, h)
        mae = float(np.mean(np.abs(p - y[-30:])))
        print(f"  rung {f.rung}  {f.name:<22} mae {mae:7.3f}  first {p[0]:7.2f}  "
              f"last {p[-1]:7.2f}  {time.time() - t0:5.2f}s")


if __name__ == "__main__":
    main()
