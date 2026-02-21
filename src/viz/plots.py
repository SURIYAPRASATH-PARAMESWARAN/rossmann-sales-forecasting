import matplotlib.pyplot as plt
import pandas as pd

def plot_series(daily: pd.DataFrame, out_path):
    plt.figure(figsize=(14,4))
    plt.plot(daily["Date"], daily["Sales"])
    plt.title("Rossmann - Total Daily Sales (Open Days Only)")
    plt.xlabel("Date"); plt.ylabel("Sales")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def plot_forecast(train_ts, test_ts, forecast_mean, out_path):
    plt.figure(figsize=(14,5))
    plt.plot(train_ts.index, train_ts, label="Train")
    plt.plot(test_ts.index, test_ts, label="Actual")
    plt.plot(test_ts.index, forecast_mean, label="Forecast")
    plt.legend()
    plt.title("SARIMA Forecast vs Actual")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

def plot_promo_bar(daily_full: pd.DataFrame, out_path):
    df = daily_full.copy()
    df["High_Promo"] = df["Promo"] > df["Promo"].median()
    promo_summary = df.groupby("High_Promo")["Sales"].mean()

    plt.figure(figsize=(8,5))
    promo_summary.plot(kind="bar")
    plt.title("Average Sales: High Promo vs Low Promo Days")
    plt.ylabel("Average Total Sales")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()

    return promo_summary
