import pandas as pd

def load_raw(train_path, store_path=None):
    train = pd.read_csv(train_path)
    train["Date"] = pd.to_datetime(train["Date"])
    if store_path is not None:
        store = pd.read_csv(store_path)
        return train, store
    return train, None

def build_daily_total_sales(train: pd.DataFrame) -> pd.DataFrame:
    # keep only open days
    train_open = train[train["Open"] == 1].copy()

    daily = (
        train_open
        .groupby("Date", as_index=False)["Sales"]
        .sum()
        .sort_values("Date")
    )
    return daily

def build_daily_with_promo(train: pd.DataFrame) -> pd.DataFrame:
    train_open = train[train["Open"] == 1].copy()

    daily_full = (
        train_open
        .groupby("Date")
        .agg({"Sales": "sum", "Promo": "sum"})
        .reset_index()
        .sort_values("Date")
    )
    return daily_full
