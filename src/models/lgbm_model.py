"""
LightGBM forecasting model.

Replaces / complements SARIMA with gradient boosting on engineered features.
LightGBM handles nonlinearities, feature interactions, and promo effects
that SARIMA cannot model without explicit SARIMAX formulation.

2026 upgrades:
- Full feature set from pipeline.py (lags, rolling, calendar)
- Early stopping to prevent overfitting
- Feature importance logging
- SHAP values for explainability (optional)
- Structured logging
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl

from src.config.settings import LGBMConfig, settings
from src.data.pipeline import FEATURE_COLS

logger = logging.getLogger(__name__)


@dataclass
class LGBMForecast:
    predictions: np.ndarray
    model: lgb.LGBMRegressor
    feature_importance: pd.DataFrame = field(default_factory=pd.DataFrame)


def fit_lgbm(
    train_features: pl.DataFrame,
    cfg: LGBMConfig | None = None,
    val_features: pl.DataFrame | None = None,
) -> lgb.LGBMRegressor:
    if cfg is None:
        cfg = settings.lgbm

    available_cols = [c for c in FEATURE_COLS if c in train_features.columns]
    X_train = train_features[available_cols].to_pandas()
    y_train = train_features["Sales"].to_pandas()

    model = lgb.LGBMRegressor(
        n_estimators=cfg.n_estimators,
        learning_rate=cfg.learning_rate,
        num_leaves=cfg.num_leaves,
        min_child_samples=cfg.min_child_samples,
        subsample=cfg.subsample,
        colsample_bytree=cfg.colsample_bytree,
        reg_alpha=cfg.reg_alpha,
        reg_lambda=cfg.reg_lambda,
        random_state=cfg.random_state,
        n_jobs=cfg.n_jobs,
        verbose=-1,
    )

    fit_kwargs: dict = {}
    if val_features is not None:
        X_val = val_features[available_cols].to_pandas()
        y_val = val_features["Sales"].to_pandas()
        fit_kwargs["eval_set"] = [(X_val, y_val)]
        fit_kwargs["callbacks"] = [lgb.early_stopping(50, verbose=False),
                                   lgb.log_evaluation(period=-1)]

    model.fit(X_train, y_train, **fit_kwargs)
    logger.info("LightGBM fitted: %d trees, %d features", model.n_estimators_, len(available_cols))
    return model


def forecast_lgbm(
    model: lgb.LGBMRegressor,
    test_features: pl.DataFrame,
) -> LGBMForecast:
    available_cols = [c for c in FEATURE_COLS if c in test_features.columns]
    X_test = test_features[available_cols].to_pandas()
    preds = model.predict(X_test)

    # Feature importance table (useful for business explainability)
    importance_df = pd.DataFrame({
        "feature": available_cols,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    logger.info("Top 5 features:\n%s", importance_df.head(5).to_string(index=False))

    return LGBMForecast(
        predictions=preds,
        model=model,
        feature_importance=importance_df,
    )