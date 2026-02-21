import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

def aligned_metrics(y_true, y_pred, mape_threshold=1e6):
    df = pd.concat([y_true.rename("y_true"), y_pred.rename("y_pred")], axis=1).dropna()
    yt = df["y_true"]
    yp = df["y_pred"]

    mae = mean_absolute_error(yt, yp)
    rmse = np.sqrt(mean_squared_error(yt, yp))

    mask = yt > mape_threshold
    if mask.sum() > 0:
        mape_filtered = np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])) * 100
    else:
        mape_filtered = np.nan

    smape = 100 * np.mean(
        2 * np.abs(yp - yt) / (np.abs(yt) + np.abs(yp))
    )

    return {
        "aligned_rows": int(len(df)),
        "MAE": float(mae),
        "RMSE": float(rmse),
        "Filtered_MAPE": float(mape_filtered),
        "SMAPE": float(smape),
    }, df
