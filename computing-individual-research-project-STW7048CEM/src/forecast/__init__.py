"""Phase 4 - the forecasting pipeline.

Modules
-------
dataset    daily and hourly spend series built from ``resource_hours``
baselines  models 1-7 of the baseline ladder (naive .. Theta)
gbm        model 8, LightGBM with a quantile objective, plus split conformal
evaluate   rolling-origin backtest, metrics, Diebold-Mariano, leakage assertion

Run:  python -m src.forecast.evaluate
"""
