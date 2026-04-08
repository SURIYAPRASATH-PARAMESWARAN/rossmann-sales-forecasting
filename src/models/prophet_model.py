"""
Prophet forecasting model wrapper.

2026 upgrades vs old version:
- Prophet handles trend + multiple seasonalities natively
- Promo added as exogenous regressor
- Linear growth (correct for aggregated retail — no saturation cap)
- clip(lower=0) on output as safety net for CI bands going negative
- Returns confidence intervals
- Structured logging
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

import pandas as pd
from prophet import Prophet

from src.config.settings import ProphetConfig, settings

logger = logging.getLogger(__name__)


@dataclass
class ProphetForecast:
    forecast: pd.DataFrame
    model: Prophet


def build_prophet_df(daily_pd: pd.DataFrame, promo_col: str | None = "Promo") -> pd.DataFrame:
    df = daily_pd.rename(columns={"Date": "ds", "Sales": "y"})

    if promo_col and promo_col in df.columns:
        max_promo = df[promo_col].max()
        if max_promo > 0:
            df["promo_norm"] = df[promo_col] / max_promo
        else:
            df["promo_norm"] = 0.0
    return df


def fit_prophet(
    train_df: pd.DataFrame,
    cfg: ProphetConfig | None = None,
    use_promo: bool = True,
) -> Prophet:
    if cfg is None:
        cfg = settings.prophet

    # Linear growth is correct for aggregated retail sales.
    # Logistic growth assumes the series approaches a saturation cap — not true here.
    # Negatives are handled by clipping the output, not by constraining the model.
    model = Prophet(
        yearly_seasonality=cfg.yearly_seasonality,
        weekly_seasonality=cfg.weekly_seasonality,
        daily_seasonality=cfg.daily_seasonality,
        seasonality_mode=cfg.seasonality_mode,
        changepoint_prior_scale=cfg.changepoint_prior_scale,
        seasonality_prior_scale=cfg.seasonality_prior_scale,
        interval_width=cfg.interval_width,
    )

    if use_promo and "promo_norm" in train_df.columns:
        model.add_regressor("promo_norm", prior_scale=10.0, mode="multiplicative")
        logger.info("Added promo_norm as multiplicative regressor")

    model.fit(train_df)
    logger.info("Prophet fitted on %d training rows", len(train_df))
    return model


def forecast_prophet(
    model: Prophet,
    future_df: pd.DataFrame,
) -> ProphetForecast:
    forecast = model.predict(future_df)

    # yhat should never go negative with linear growth on retail data,
    # but CI bands (yhat_lower) can — clip both as a safety net only.
    forecast["yhat"]       = forecast["yhat"].clip(lower=0)
    forecast["yhat_lower"] = forecast["yhat_lower"].clip(lower=0)

    return ProphetForecast(forecast=forecast, model=model)


def make_future_df(
    model: Prophet,
    test_df: pd.DataFrame,
) -> pd.DataFrame:
    future = test_df[["ds"]].copy()
    if "promo_norm" in test_df.columns:
        future["promo_norm"] = test_df["promo_norm"].values
    return future