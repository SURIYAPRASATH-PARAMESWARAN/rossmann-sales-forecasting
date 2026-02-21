import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.config.paths import get_paths
from src.data.make_timeseries import load_raw, build_daily_total_sales, build_daily_with_promo
from src.models.sarima import fit_sarima, forecast_steps
from src.evaluation.metrics import aligned_metrics
from src.evaluation.baselines import compare_baselines
from src.viz.plots import plot_series, plot_forecast, plot_promo_bar

def main():
    project_root = Path(__file__).resolve().parent
    P = get_paths(project_root)

    train_path = P["data_raw"] / "train.csv"
    store_path = P["data_raw"] / "store.csv"

    train, _ = load_raw(train_path, store_path)

    # Build core series
    daily = build_daily_total_sales(train)
    daily.to_csv(P["data_processed"] / "daily_total_sales.csv", index=False)

    # Plot series
    plot_series(daily, P["report_fig"] / "01_daily_total_sales.png")

    # Promo impact plot + table
    daily_full = build_daily_with_promo(train)
    promo_summary = plot_promo_bar(daily_full, P["report_fig"] / "06_promo_impact.png")
    promo_summary.to_csv(P["report_tab"] / "promo_impact_summary.csv")

    # Model split
    ts = daily.set_index("Date")["Sales"]
    split_date = "2015-01-01"
    train_ts = ts[:split_date]
    test_ts = ts[split_date:]

    # Fit SARIMA on train
    results = fit_sarima(train_ts, order=(1,0,1), seasonal_order=(1,1,1,7))
    fc = forecast_steps(results, steps=len(test_ts))

    # Plot forecast
    plot_forecast(train_ts, test_ts, fc, P["report_fig"] / "09_sarima_forecast.png")

    # Evaluate SARIMA
    sarima_metrics, df_sarima = aligned_metrics(test_ts, fc, mape_threshold=1e6)

    # Baselines
    pred_lag1, pred_lag7 = compare_baselines(test_ts, ts)
    lag1_metrics, _ = aligned_metrics(test_ts, pred_lag1, mape_threshold=1e6)
    lag7_metrics, _ = aligned_metrics(test_ts, pred_lag7, mape_threshold=1e6)

    # Save forecast vs actual for Power BI
    df_sarima.to_csv(P["report_tab"] / "forecast_vs_actual_test.csv", index=True)

    # Comparison table
    comparison = pd.DataFrame([
        {"model":"SARIMA(1,0,1)(1,1,1,7)", **sarima_metrics},
        {"model":"Naive_lag1", **lag1_metrics},
        {"model":"Naive_lag7", **lag7_metrics},
    ])
    comparison.to_csv(P["report_tab"] / "model_comparison.csv", index=False)

    print("DONE ✅ Outputs saved to reports/figures and reports/tables")
    print(comparison)

if __name__ == "__main__":
    main()
