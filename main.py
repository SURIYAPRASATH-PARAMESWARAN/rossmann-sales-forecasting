"""
Main pipeline — 2026 edition (final).

Run: python main.py

Orchestrates:
1. Load + validate raw data (Polars + Pydantic)
2. Feature engineering
3. Time-based train/test split
4. Fit Prophet (logistic growth, no negatives, promo regressor)
5. Boosting race — LightGBM vs XGBoost vs CatBoost (auto-selects winner)
6. Ensemble — average of Prophet + boosting winner
7. Anomaly detection — flag dates all models missed badly
8. Evaluate all models + baselines
9. Save all figures and tables
10. Production monitoring: rolling RMSE drift plot

Exit codes:
  0 — success
  1 — data validation error
  2 — unexpected runtime error
"""
from __future__ import annotations

import logging
import sys

import pandas as pd

from src.config.settings import settings
from src.data.pipeline import (
    FEATURE_COLS,
    build_daily_total_sales,
    build_daily_with_promo,
    build_features,
    load_raw,
)
from src.evaluation.metrics import aligned_metrics, compute_all_baselines, rolling_rmse
from src.models.boosting_race import _get_xy, race
from src.models.prophet_model import (
    build_prophet_df,
    fit_prophet,
    forecast_prophet,
    make_future_df,
)
from src.viz.plots import (
    plot_anomalies,
    plot_ensemble,
    plot_feature_importance,
    plot_forecast_with_ci,
    plot_promo_bar,
    plot_rolling_rmse,
    plot_series,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def main() -> int:
    P = settings.paths
    P.make_dirs()

    # ------------------------------------------------------------------
    # 1. Load + validate
    # ------------------------------------------------------------------
    try:
        train, _ = load_raw(P.data_raw / "train.csv", P.data_raw / "store.csv")
    except ValueError as e:
        logger.error("Data validation failed: %s", e)
        return 1

    # ------------------------------------------------------------------
    # 2. Build core series
    # ------------------------------------------------------------------
    daily_pl = build_daily_total_sales(train, open_only=settings.data.open_days_only)
    daily_pd = daily_pl.to_pandas()
    daily_pd.to_csv(P.data_processed / "daily_total_sales.csv", index=False)
    plot_series(daily_pd, P.report_fig / "01_daily_total_sales.png")

    daily_full_pl = build_daily_with_promo(train)
    daily_full_pd = daily_full_pl.to_pandas()
    promo_summary = plot_promo_bar(daily_full_pd, P.report_fig / "06_promo_impact.png")
    promo_summary.to_csv(P.report_tab / "promo_impact_summary.csv", index=False)

    # ------------------------------------------------------------------
    # 3. Time-based split
    # ------------------------------------------------------------------
    split_date = pd.Timestamp(settings.data.split_date)
    ts = daily_pd.set_index("Date")["Sales"]
    train_ts = ts[ts.index < split_date]
    test_ts  = ts[ts.index >= split_date]
    logger.info("Split: %d train days / %d test days", len(train_ts), len(test_ts))

    # ------------------------------------------------------------------
    # 4a. Prophet (logistic growth — no negatives, promo regressor)
    # ------------------------------------------------------------------
    prophet_df_full = build_prophet_df(daily_full_pd, promo_col="Promo")
    prophet_train   = prophet_df_full[prophet_df_full["ds"] < split_date]
    prophet_test    = prophet_df_full[prophet_df_full["ds"] >= split_date]

    prophet_model  = fit_prophet(prophet_train, use_promo=True)
    future_df      = make_future_df(prophet_model, prophet_test)
    prophet_result = forecast_prophet(prophet_model, future_df)

    fc_prophet    = prophet_result.forecast.set_index("ds")
    prophet_mean  = fc_prophet["yhat"].rename("yhat")
    prophet_lower = fc_prophet["yhat_lower"]
    prophet_upper = fc_prophet["yhat_upper"]

    plot_forecast_with_ci(
        train_ts=train_ts,
        test_ts=test_ts,
        forecast_mean=prophet_mean,
        out_path=P.report_fig / "09_prophet_forecast.png",
        lower=prophet_lower,
        upper=prophet_upper,
        model_name="Prophet",
    )

    # ------------------------------------------------------------------
    # 4b. Boosting race — LightGBM vs XGBoost vs CatBoost
    # ------------------------------------------------------------------
    features_df = build_features(daily_pl)
    train_feat  = features_df.filter(features_df["Date"] < split_date.to_pydatetime().date())
    test_feat   = features_df.filter(features_df["Date"] >= split_date.to_pydatetime().date())

    winner_name, winner_model, race_results = race(
        train_feat, test_feat,
        mape_threshold=settings.data.mape_threshold,
    )
    race_results.to_csv(P.report_tab / "boosting_race.csv", index=False)
    logger.info("Boosting race results:\n%s", race_results.to_string(index=False))

    X_test, _     = _get_xy(test_feat)
    test_dates    = pd.to_datetime(test_feat["Date"].to_pandas())
    winner_series = pd.Series(winner_model.predict(X_test), index=test_dates)

    plot_forecast_with_ci(
        train_ts=train_ts,
        test_ts=test_ts,
        forecast_mean=winner_series,
        out_path=P.report_fig / "10_boosting_winner_forecast.png",
        model_name=winner_name,
    )

    # FIX: feature importance title now uses actual winner name
    if hasattr(winner_model, "feature_importances_"):
        available_cols = [c for c in FEATURE_COLS if c in test_feat.columns]
        importance_df = pd.DataFrame({
            "feature":    available_cols,
            "importance": winner_model.feature_importances_,
        }).sort_values("importance", ascending=False)
        plot_feature_importance(
            importance_df,
            P.report_fig / "11_feature_importance.png",
            model_name=winner_name,
        )

    # ------------------------------------------------------------------
    # 4c. Ensemble — average of Prophet + boosting winner
    # ------------------------------------------------------------------
    prophet_aligned = prophet_mean.loc[test_ts.index]
    winner_aligned  = winner_series.reindex(test_ts.index)

    all_predictions = {
        "Prophet":   prophet_aligned,
        winner_name: winner_aligned,
    }

    ensemble_series = plot_ensemble(
        actual=test_ts,
        predictions=all_predictions,
        out_path=P.report_fig / "13_ensemble_forecast.png",
    )

    # ------------------------------------------------------------------
    # 5. Anomaly detection
    # ------------------------------------------------------------------
    anomaly_df = plot_anomalies(
        actual=test_ts,
        predictions=all_predictions,
        out_path=P.report_fig / "14_anomaly_flags.png",
        error_pct_threshold=30.0,
    )
    anomaly_df.to_csv(P.report_tab / "anomaly_flags.csv", index=False)
    logger.info("Flagged %d anomaly dates (>30%% error)", len(anomaly_df))

    # ------------------------------------------------------------------
    # 6. Evaluation — all models + ensemble + baselines
    # ------------------------------------------------------------------
    mape_t = settings.data.mape_threshold

    prophet_metrics  = aligned_metrics(
        test_ts, prophet_aligned,
        mape_threshold=mape_t,
        lower=prophet_lower.loc[test_ts.index],
        upper=prophet_upper.loc[test_ts.index],
    )
    winner_metrics   = aligned_metrics(test_ts, winner_aligned,  mape_threshold=mape_t)
    ensemble_metrics = aligned_metrics(test_ts, ensemble_series, mape_threshold=mape_t)
    baselines_df     = compute_all_baselines(test_ts, ts, mape_threshold=mape_t)

    comparison = pd.concat([
        pd.DataFrame([{"model": "Ensemble",        **ensemble_metrics}]),
        pd.DataFrame([{"model": winner_name,        **winner_metrics}]),
        pd.DataFrame([{"model": "Prophet+Promo",    **prophet_metrics}]),
        baselines_df,
    ], ignore_index=True).sort_values("RMSE")

    comparison.to_csv(P.report_tab / "model_comparison.csv", index=False)
    logger.info("Final model comparison:\n%s", comparison.to_string(index=False))

    # ------------------------------------------------------------------
    # 7. Rolling RMSE drift monitor
    # ------------------------------------------------------------------
    plot_rolling_rmse(
        actual=test_ts,
        predictions={
            "Ensemble":   ensemble_series,
            "Prophet":    prophet_aligned,
            winner_name:  winner_aligned,
            "Naive_lag7": ts.shift(7).loc[test_ts.index],
        },
        window=settings.evaluation.rolling_window_days,
        out_path=P.report_fig / "12_rolling_rmse_drift.png",
    )

    # ------------------------------------------------------------------
    # 8. Save full forecast output for Power BI / reporting
    # ------------------------------------------------------------------
    output_df = pd.DataFrame({
        "date":            test_ts.index,
        "actual":          test_ts.values,
        "prophet_yhat":    prophet_aligned.values,
        "prophet_lower":   prophet_lower.loc[test_ts.index].values,
        "prophet_upper":   prophet_upper.loc[test_ts.index].values,
        f"{winner_name.lower()}_yhat": winner_aligned.values,
        "ensemble_yhat":   ensemble_series.values,
    })
    output_df.to_csv(P.report_tab / "forecast_vs_actual_test.csv", index=False)

    logger.info("Pipeline complete. Outputs saved to %s", P.project_root)
    return 0


if __name__ == "__main__":
    sys.exit(main())