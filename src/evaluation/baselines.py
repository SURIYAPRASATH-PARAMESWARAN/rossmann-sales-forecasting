import pandas as pd

def naive_lag(ts, lag: int):
    # returns a series aligned to original index (shifted)
    return ts.shift(lag)

def compare_baselines(test_ts, full_ts):
    # full_ts is the full series so shift works across split boundary
    pred_lag1 = naive_lag(full_ts, 1).loc[test_ts.index]
    pred_lag7 = naive_lag(full_ts, 7).loc[test_ts.index]
    return pred_lag1, pred_lag7
