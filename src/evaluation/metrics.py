"""
Evaluation metrics and baseline comparisons.

2026 upgrades vs old version:
- Added confidence interval coverage metric (new — only possible with Prophet)
- Rolling RMSE for production drift monitoring
- Cleaner aligned_metrics signature (accepts numpy arrays directly)
- Stronger baselines: seasonal naive + 4-week moving average added
- sklearn.metrics.mean_squared_error: squared kwarg removed (was deprecated, now gone)
"""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Core metrics
# ---------------------------------------------------------------------------

def aligned_metrics(
    y_true: pd.Series | np.ndarray,
    y_pred: pd.Series | np.ndarray,
    mape_threshold: float = 1e4,
    lower: pd.Series | np.ndarray | None = None,
    upper: pd.Series | np.ndarray | None = None,
) -> dict[str, float]:
    """
    Returns MAE, RMSE, filtered MAPE, SMAPE, and optionally CI coverage.

    mape_threshold: skip MAPE denominator when actual < this value.
                    Set to ~10% of typical daily sales to avoid exploding %.
    lower / upper:  confidence interval bounds (Prophet output). If provided,
                    adds 'ci_coverage' — fraction of actuals inside the interval.
    """
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)

    # Drop NaN pairs
    mask_valid = ~(np.isnan(yt) | np.isnan(yp))
    yt, yp = yt[mask_valid], yp[mask_valid]

    if len(yt) == 0:
        logger.warning("No valid rows after NaN drop — returning NaN metrics")
        return {k: float("nan") for k in ["n", "MAE", "RMSE", "Filtered_MAPE", "SMAPE"]}

    mae  = float(np.mean(np.abs(yt - yp)))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))

    mape_mask = yt > mape_threshold
    if mape_mask.sum() > 0:
        mape_filtered = float(np.mean(np.abs((yt[mape_mask] - yp[mape_mask]) / yt[mape_mask])) * 100)
    else:
        mape_filtered = float("nan")

    denom = np.abs(yt) + np.abs(yp)
    smape = float(100 * np.mean(np.where(denom > 0, 2 * np.abs(yp - yt) / denom, 0.0)))

    result: dict[str, float] = {
        "n": float(len(yt)),
        "MAE": mae,
        "RMSE": rmse,
        "Filtered_MAPE": mape_filtered,
        "SMAPE": smape,
    }

    if lower is not None and upper is not None:
        lo = np.asarray(lower, dtype=float)[mask_valid]
        hi = np.asarray(upper, dtype=float)[mask_valid]
        ci_coverage = float(np.mean((yt >= lo) & (yt <= hi)) * 100)
        result["CI_coverage_pct"] = ci_coverage

    return result


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

def seasonal_naive(ts: pd.Series, period: int = 7) -> pd.Series:
    """y_t = y_{t-period}  (lag-7 = strong retail baseline)"""
    return ts.shift(period)


def moving_average(ts: pd.Series, window: int = 28) -> pd.Series:
    """Rolling mean of the past `window` days (shift(1) prevents leakage)."""
    return ts.shift(1).rolling(window, min_periods=window // 2).mean()


def compute_all_baselines(
    test_ts: pd.Series,
    full_ts: pd.Series,
    mape_threshold: float = 1e4,
) -> pd.DataFrame:
    """
    Returns a DataFrame of baseline metrics for:
    - Naive lag-1
    - Naive lag-7 (seasonal naive, weekly)
    - Moving average (28-day)
    """
    rows = []
    baselines = {
        "Naive_lag1": seasonal_naive(full_ts, 1),
        "Naive_lag7": seasonal_naive(full_ts, 7),
        "MovingAvg_28": moving_average(full_ts, 28),
    }
    for name, pred in baselines.items():
        aligned = pred.loc[test_ts.index]
        m = aligned_metrics(test_ts, aligned, mape_threshold)
        rows.append({"model": name, **m})

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Production monitoring
# ---------------------------------------------------------------------------

def rolling_rmse(
    actual: pd.Series,
    predicted: pd.Series,
    window: int = 14,
) -> pd.Series:
    """
    Rolling RMSE over `window` days.
    Use this in production to detect model drift.
    Alert if rolling RMSE rises >20% above the training-period baseline.
    """
    errors_sq = (actual - predicted) ** 2
    return errors_sq.rolling(window).mean().apply(np.sqrt)