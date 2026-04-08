"""
Visualization module.

Fixes in this version:
- Feature importance title now uses the actual model name (not hardcoded "LightGBM")
- Anomaly flag plot added
- Ensemble forecast plot added
- Seaborn palette FutureWarning fixed
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import pandas as pd
import numpy as np
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted", font_scale=1.05)
FIGSIZE_WIDE = (14, 4)
FIGSIZE_MED  = (10, 5)


def plot_series(daily: pd.DataFrame, out_path: Path) -> plt.Figure:
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    ax.plot(daily["Date"], daily["Sales"], linewidth=0.9, color="#2d6a9f")
    ax.set_title("Rossmann — Total daily sales (open days only)")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales (€)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return fig


def plot_forecast_with_ci(
    train_ts: pd.Series,
    test_ts: pd.Series,
    forecast_mean: pd.Series,
    out_path: Path,
    lower: pd.Series | None = None,
    upper: pd.Series | None = None,
    model_name: str = "Forecast",
) -> plt.Figure:
    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    ax.plot(train_ts.index, train_ts, label="Train", color="#aaaaaa", linewidth=0.8)
    ax.plot(test_ts.index, test_ts, label="Actual", color="#2d6a9f", linewidth=1.5)
    ax.plot(forecast_mean.index, forecast_mean, label=model_name,
            color="#e05b2a", linewidth=1.5, linestyle="--")

    if lower is not None and upper is not None:
        ax.fill_between(
            forecast_mean.index, lower, upper,
            alpha=0.18, color="#e05b2a", label="95% CI"
        )

    ax.set_ylim(bottom=0)   # FIX: y-axis never goes below 0
    ax.legend(frameon=False)
    ax.set_title(f"{model_name} — Forecast vs actual")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales (€)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return fig


def plot_promo_bar(daily_full: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    df = daily_full.copy()
    df["High_Promo"] = df["Promo"] > df["Promo"].median()
    promo_summary = df.groupby("High_Promo")["Sales"].mean().reset_index()
    promo_summary["label"] = promo_summary["High_Promo"].map({True: "High promo", False: "Low promo"})

    fig, ax = plt.subplots(figsize=(7, 4))
    # FIX: assign hue to silence seaborn FutureWarning
    sns.barplot(
        data=promo_summary, x="label", y="Sales",
        hue="label", palette=["#aaaaaa", "#2d6a9f"],
        legend=False, ax=ax,
    )
    ax.set_title("Average daily sales: high vs low promo days")
    ax.set_ylabel("Average total sales (€)")
    ax.set_xlabel("")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return promo_summary


def plot_feature_importance(
    importance_df: pd.DataFrame,
    out_path: Path,
    top_n: int = 15,
    model_name: str = "Model",      # FIX: accept model name so title is correct
) -> plt.Figure:
    top = importance_df.head(top_n).sort_values("importance")
    fig, ax = plt.subplots(figsize=(8, top_n * 0.45 + 1))
    ax.barh(top["feature"], top["importance"], color="#2d6a9f")
    ax.set_title(f"{model_name} — Top {top_n} feature importances")   # FIX: uses actual winner name
    ax.set_xlabel("Importance (split count)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return fig


def plot_rolling_rmse(
    actual: pd.Series,
    predictions: dict[str, pd.Series],
    window: int = 14,
    out_path: Path | None = None,
) -> plt.Figure:
    from src.evaluation.metrics import rolling_rmse

    fig, ax = plt.subplots(figsize=FIGSIZE_MED)
    colors = ["#2d6a9f", "#e05b2a", "#aaaaaa", "#5a9e6f"]

    for (name, pred), color in zip(predictions.items(), colors):
        rr = rolling_rmse(actual, pred, window)
        ax.plot(rr.index, rr, label=name, color=color, linewidth=1.4)

    ax.set_title(f"Rolling {window}-day RMSE (production drift monitor)")
    ax.set_ylabel("RMSE")
    ax.set_xlabel("Date")
    ax.legend(frameon=False)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate()
    fig.tight_layout()

    if out_path:
        fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return fig


def plot_anomalies(
    actual: pd.Series,
    predictions: dict[str, pd.Series],
    out_path: Path,
    error_pct_threshold: float = 30.0,
) -> pd.DataFrame:
    """
    Flags dates where ALL models were off by more than error_pct_threshold %.
    These are genuine anomaly events the models couldn't predict (e.g. surprise promos).
    Saves a plot and returns a DataFrame of flagged dates.
    """
    # Average prediction across all models
    pred_df = pd.DataFrame(predictions)
    avg_pred = pred_df.mean(axis=1)

    pct_error = ((actual - avg_pred).abs() / actual.clip(lower=1)) * 100
    anomaly_mask = pct_error > error_pct_threshold
    anomaly_dates = actual[anomaly_mask]

    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    ax.plot(actual.index, actual, color="#2d6a9f", linewidth=1.2, label="Actual")
    ax.plot(avg_pred.index, avg_pred, color="#e05b2a", linewidth=1.2,
            linestyle="--", label="Avg forecast")
    ax.scatter(anomaly_dates.index, anomaly_dates.values,
               color="#c0392b", zorder=5, s=40, label=f"Anomaly (>{error_pct_threshold}% error)")

    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    ax.set_title(f"Anomaly detection — dates where all models erred >{error_pct_threshold}%")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales (€)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    anomaly_df = pd.DataFrame({
        "date":       anomaly_dates.index,
        "actual":     anomaly_dates.values,
        "avg_forecast": avg_pred[anomaly_mask].values,
        "pct_error":  pct_error[anomaly_mask].values,
    }).sort_values("pct_error", ascending=False)

    return anomaly_df


def plot_ensemble(
    actual: pd.Series,
    predictions: dict[str, pd.Series],
    out_path: Path,
) -> pd.Series:
    """
    Simple average ensemble of all model predictions.
    Plots ensemble vs actual and returns the ensemble series.
    """
    pred_df = pd.DataFrame(predictions)
    ensemble = pred_df.mean(axis=1)

    fig, ax = plt.subplots(figsize=FIGSIZE_WIDE)
    ax.plot(actual.index, actual, color="#2d6a9f", linewidth=1.5, label="Actual")
    for name, pred in predictions.items():
        ax.plot(pred.index, pred, linewidth=0.8, linestyle="--", alpha=0.4, label=name)
    ax.plot(ensemble.index, ensemble, color="#27ae60", linewidth=2.0, label="Ensemble (avg)")

    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    ax.set_title("Ensemble forecast vs actual")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales (€)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)

    return ensemble