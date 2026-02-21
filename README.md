# Rossmann Sales Forecasting (Time Series)

Forecast total daily sales for Rossmann stores using classical time-series modeling and strong baselines.
The goal is to understand trend and seasonality, explain anomaly spikes driven by promotions, and evaluate forecasts using proper time-based validation.

---

## Problem
Retail demand is highly seasonal and affected by business actions like promotions.  
This project builds a forecasting pipeline to:
- Diagnose trend and weekly seasonality
- Detect and analyze anomaly spikes
- Quantify the promotion impact
- Compare SARIMA vs strong naive baselines
- Produce actionable business insights and a production monitoring plan

---

## Data
Source: Rossmann Store Sales (train/store)  
Files used (in `data/raw/`):
- `train.csv` (daily sales per store)
- `store.csv` (store metadata)

Target for forecasting:
- **Total daily sales (aggregated across all open stores)**

Preprocessing choices:
- Filtered to `Open == 1` before aggregation to avoid closed-day distortions.
- Aggregated to daily totals: `Date -> sum(Sales)`

Processed output:
- `data/processed/daily_total_sales.csv`

---

## Project Structure
- `notebooks/` → exploration + modeling workflow
- `data/raw/` → raw CSV files
- `data/processed/` → cleaned time series used for modeling
- `reports/figures/` → saved plots
- `reports/tables/` → saved tables (EDA + evaluation)

---

## Exploratory Analysis (EDA)
Key outputs saved to `reports/figures/`:
- `01_daily_total_sales.png` — total daily sales series
- `02_weekly_sales.png` — weekly aggregated sales
- `03_monthly_sales.png` — monthly aggregated sales

Findings:
- Strong weekly “saw-tooth” pattern typical of retail operations.
- Multiple large spikes suggesting external events (promotions/holidays).
- No missing dates after aggregation (see `reports/tables/missing_dates.csv`).

---

## Seasonality Decomposition
Saved plot:
- `04_decomposition_weekly.png`

Findings:
- Clear weekly seasonality (period = 7).
- Residuals show spikes/outliers → motivates anomaly analysis.

---

## Anomaly Detection
Saved outputs:
- `05_anomaly_spikes.png` — daily series with top 1% spikes highlighted
- `reports/tables/anomaly_days_top1pct.csv` — anomaly dates

Interpretation:
- Spikes cluster around specific periods, consistent with promotions/holiday demand.

---

## Promotion Impact (Explaining Spikes)
Saved outputs:
- `06_promo_impact.png` — average sales comparison
- `reports/tables/promo_impact_summary.csv`

Finding:
- **High promotion days have much higher average sales than low promotion days**, indicating promotions are a major driver of volatility and anomaly spikes.

---

## Modeling Approach
### 1) Classical Model: SARIMA
Model:
- `SARIMA(1,0,1)(1,1,1,7)`

Why:
- ACF/PACF showed strong spikes at lags 7, 14, 21... → weekly seasonality.
- Seasonal differencing helps capture weekly structure.

Forecasting method:
- Time-based split (train before 2015-01-01, test after)
- Fit on train, forecast entire test window

Saved plot:
- `09_sarima_forecast.png`

---

## Evaluation (Time-Based)
A common issue with percentage metrics:
- **MAPE can explode when actual sales are very small (near-zero denominators)**.
To avoid misleading results, this project reports:
- MAE
- RMSE
- Filtered MAPE (only when actual > threshold)
- SMAPE

Baseline comparisons:
- Naive lag-1: `y_t = y_{t-1}`
- Naive lag-7: `y_t = y_{t-7}` (strong retail weekly baseline)

Saved table:
- `reports/tables/model_comparison_v1.csv`

Summary:
- SARIMA improved MAE/RMSE and filtered MAPE compared to both naive baselines.
- Lag-7 can remain competitive under symmetric percentage metrics due to dominant weekly structure.

---

## Business Impact
Practical implications:
- Forecasting weekly demand supports staffing and inventory planning.
- Promotions strongly affect demand; ignoring promotions leads to forecast errors during spikes.
- A business-aware forecasting system should track promotional calendars and monitor error during high-promo periods.

---

## Production Considerations
Recommended monitoring + retraining strategy:
- Track rolling 14-day RMSE/SMAPE.
- Retrain monthly OR trigger retraining if rolling error increases significantly (e.g., >20% above recent baseline).
- Log predictions vs actuals daily.
- Re-check seasonality and drift quarterly.

---

## How to Run
1. Place `train.csv`, `test.csv`, `store.csv` into `data/raw/`
2. Run the notebook:
   - `notebooks/01_eda_build_timeseries.ipynb`
3. Outputs will be saved automatically into:
   - `reports/figures/`
   - `reports/tables/`
   - `data/processed/`

---

## Next Extensions (Optional)
- SARIMAX with promotions as exogenous regressor (expected to improve spike forecasts)
- Prophet with holiday/regressor support
- LSTM sequence model comparison
- Store-level hierarchical forecasting
