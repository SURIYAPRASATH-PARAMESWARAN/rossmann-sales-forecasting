# Rossmann Sales Forecasting — 2026 Edition

Forecast total daily Rossmann sales using a modern ML pipeline.
Upgraded from SARIMA-only to a full **Prophet + Boosting Race + Ensemble** pipeline with data validation, feature engineering, anomaly detection, confidence intervals, and production monitoring.

---

## What changed from v1

| Area | Old (v1) | New (2026) |
|---|---|---|
| Data loading | pandas `read_csv` | **Polars** (5-10× faster) |
| Data validation | None | **Pydantic v2** schema checks on raw CSV |
| Config | Scattered hardcoded values | **Pydantic Settings** singleton + env var overrides |
| Core model | SARIMA(1,0,1)(1,1,1,7) | **Prophet** (multiplicative seasonality + promo regressor) |
| Boosting | None | **LightGBM vs XGBoost vs CatBoost race** — auto-selects winner |
| Ensemble | None | **Average ensemble** of Prophet + boosting winner |
| Promo handling | Separate EDA only | Regressor in Prophet, lag features in boosting models |
| Confidence intervals | None | Prophet 95% CI bands, clipped at 0 |
| Anomaly detection | None | **Flags dates where all models erred >30%** + saves CSV |
| Baselines | lag-1, lag-7 | lag-1, lag-7, 28-day moving average |
| Feature engineering | None | 18 features: lags, rolling stats, calendar, trend index |
| Feature importance | None | **Winner model importance chart** (correct model name) |
| Production monitoring | Described in README only | **Rolling 14-day RMSE drift plot** generated automatically |
| Logging | `print()` everywhere | `logging` with timestamps and levels |

---

## Results (final run)

| Model | RMSE | SMAPE | Notes |
|---|---|---|---|
| **Ensemble** | **1.43M** | **25.45%** | Prophet + XGBoost average |
| XGBoost | 1.29M | 23.97% | Boosting race winner |
| CatBoost | 1.33M | 24.22% | |
| LightGBM | 1.46M | 25.93% | |
| Prophet+Promo | 1.86M | 34.72% | CI coverage: 83.96% |
| Naive lag-7 | 3.09M | 32.87% | Strong retail baseline |
| Moving avg 28 | 3.23M | 48.11% | |
| Naive lag-1 | 4.68M | 67.62% | |

XGBoost won the boosting race on this dataset. CatBoost and LightGBM are competitive — the winner may differ on other data splits or store-level forecasting.

---

## Project structure

```
rossmann_2026/
├── main.py                          # full pipeline entry point
├── requirements.txt
├── src/
│   ├── config/
│   │   └── settings.py              # all tunable params (Pydantic Settings)
│   ├── data/
│   │   └── pipeline.py              # load → validate → feature engineering (Polars)
│   ├── models/
│   │   ├── prophet_model.py         # Prophet wrapper (linear growth, promo regressor)
│   │   ├── lgbm_model.py            # standalone LightGBM wrapper
│   │   └── boosting_race.py         # LightGBM vs XGBoost vs CatBoost race
│   ├── evaluation/
│   │   └── metrics.py               # MAE, RMSE, SMAPE, CI coverage, rolling RMSE
│   └── viz/
│       └── plots.py                 # all figures
├── data/
│   ├── raw/                         # drop train.csv + store.csv here
│   └── processed/
└── reports/
    ├── figures/
    └── tables/
```

---

## Key outputs

| File | Description |
|---|---|
| `reports/figures/01_daily_total_sales.png` | Full daily sales series |
| `reports/figures/06_promo_impact.png` | High vs low promo day sales comparison |
| `reports/figures/09_prophet_forecast.png` | Prophet forecast with 95% CI shading |
| `reports/figures/10_boosting_winner_forecast.png` | Boosting race winner forecast |
| `reports/figures/11_feature_importance.png` | Winner model top 15 feature importances |
| `reports/figures/12_rolling_rmse_drift.png` | 14-day rolling RMSE production monitor |
| `reports/figures/13_ensemble_forecast.png` | Ensemble forecast vs actual |
| `reports/figures/14_anomaly_flags.png` | Dates flagged where all models erred >30% |
| `reports/tables/boosting_race.csv` | Full RMSE / SMAPE for all 3 boosting models |
| `reports/tables/model_comparison.csv` | Final comparison: all models + baselines |
| `reports/tables/anomaly_flags.csv` | Anomaly dates with actual, forecast, % error |
| `reports/tables/forecast_vs_actual_test.csv` | Raw predictions for Power BI / reporting |

---

## How to run

```bash
pip install -r requirements.txt
# Place train.csv and store.csv in data/raw/
python main.py
```

---

## Stack

| Tool | Version | Purpose |
|---|---|---|
| Polars | ≥0.20 | Fast data loading and transforms |
| Pandas | ≥2.2 | Prophet / sklearn interface layer |
| Pydantic v2 | ≥2.6 | Data schema validation |
| Pydantic Settings | ≥2.2 | Centralised config with env var overrides |
| Prophet | ≥1.1.5 | Trend + seasonality + promo regressor |
| LightGBM | ≥4.3 | Gradient boosting (race contestant) |
| XGBoost | ≥3.0 | Gradient boosting (race winner on this data) |
| CatBoost | ≥1.2 | Gradient boosting with native categoricals |
| scikit-learn | ≥1.4 | Metrics + TimeSeriesSplit |
| Matplotlib | ≥3.8 | All figures |
| Seaborn | ≥0.13 | Plot theming |
| PyArrow | any | Polars → Pandas conversion |

---

## Tuning without touching code

All parameters live in `src/config/settings.py`. Override any of them via environment variables:

```bash
# Windows PowerShell
$env:ROSSMANN_DATA__SPLIT_DATE="2014-07-01"
$env:ROSSMANN_PROPHET__CHANGEPOINT_PRIOR_SCALE="0.1"
python main.py

# Linux / Mac
ROSSMANN_DATA__SPLIT_DATE=2014-07-01 python main.py
```

---

## Key findings

- **XGBoost beat LightGBM and CatBoost** on this dataset. Always race models — you can't know the winner in advance.
- **Ensemble beats Prophet alone** by ~23% RMSE but XGBoost alone is still the single best model because the ensemble is dragged up by Prophet's higher error.
- **day_of_week is the dominant feature** (0.5 importance) — the weekly retail cycle drives more variance than any lag or rolling feature.
- **Promotions drive ~2x average daily sales** on high promo days vs low promo days.
- **30 anomaly dates** flagged where all models erred >30% — these cluster around holiday periods and are worth investigating against the promotional calendar.
- **Prophet CI coverage = 83.96%** against a target of 95% — slightly underconfident, typical for multiplicative seasonality on aggregated data.

---

## Next extensions

- **SHAP values** — per-prediction explainability for the XGBoost model (`shap.TreeExplainer`, one import away)
- **TimeSeriesSplit CV** — replace single train/test split with rolling cross-validation for more robust evaluation
- **Store-level hierarchical forecasting** — run the pipeline per store instead of aggregated
- **Optuna hyperparameter tuning** — tune XGBoost `max_depth`, `n_estimators`, `learning_rate` automatically
- **MLflow experiment tracking** — log metrics and artifacts per run for reproducibility
- **N-HiTS / N-BEATS** — deep learning time series models via `neuralforecast` for long-horizon comparison