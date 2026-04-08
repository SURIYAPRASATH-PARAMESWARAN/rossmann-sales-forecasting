"""
Boosting model race — LightGBM vs XGBoost vs CatBoost.

Run all three on the same features, same split, compare metrics,
auto-select the winner by RMSE.

Usage: called from main.py, replaces the single fit_lgbm() call.
"""
from __future__ import annotations

import logging

import lightgbm as lgb
import numpy as np
import pandas as pd
import polars as pl
from catboost import CatBoostRegressor
from xgboost import XGBRegressor

from src.data.pipeline import FEATURE_COLS
from src.evaluation.metrics import aligned_metrics

logger = logging.getLogger(__name__)

# Categoricals CatBoost handles natively — no label encoding needed
CAT_FEATURES = ["day_of_week", "month", "quarter", "is_weekend"]


def _get_xy(df: pl.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    available = [c for c in FEATURE_COLS if c in df.columns]
    X = df[available].to_pandas()
    y = df["Sales"].to_pandas()
    return X, y


def race(
    train_feat: pl.DataFrame,
    test_feat: pl.DataFrame,
    mape_threshold: float = 1e4,
) -> tuple[str, object, pd.DataFrame]:
    """
    Fits LightGBM, XGBoost, and CatBoost on the same split.
    Returns (winner_name, winner_model, results_dataframe).
    """
    X_train, y_train = _get_xy(train_feat)
    X_test,  y_test  = _get_xy(test_feat)

    test_dates = pd.to_datetime(test_feat["Date"].to_pandas())

    cat_cols_present = [c for c in CAT_FEATURES if c in X_train.columns]
    cat_indices = [X_train.columns.tolist().index(c) for c in cat_cols_present]

    models = {
        "LightGBM": lgb.LGBMRegressor(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=63,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=500,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1,
            verbosity=0,
        ),
        "CatBoost": CatBoostRegressor(
            iterations=500,
            learning_rate=0.05,
            depth=6,
            cat_features=cat_indices,   # native categoricals — no encoding needed
            random_seed=42,
            verbose=0,
        ),
    }

    rows = []
    fitted: dict[str, object] = {}

    for name, model in models.items():
        logger.info("Fitting %s ...", name)
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        fitted[name] = model

        pred_series = pd.Series(preds, index=test_dates)
        actual_series = pd.Series(y_test.values, index=test_dates)
        m = aligned_metrics(actual_series, pred_series, mape_threshold)
        rows.append({"model": name, **m})
        logger.info("%s → RMSE %.0f | SMAPE %.2f%%", name, m["RMSE"], m["SMAPE"])

    results_df = pd.DataFrame(rows).sort_values("RMSE")
    winner_name = results_df.iloc[0]["model"]
    winner_model = fitted[winner_name]

    logger.info("Winner: %s (RMSE %.0f)", winner_name, results_df.iloc[0]["RMSE"])
    return winner_name, winner_model, results_df