"""
Data loading and feature engineering pipeline.

2026 upgrades vs old version:
- Polars instead of pandas for 5-10x faster transforms on large CSVs
- Pydantic schema validation on raw data before anything runs
- Proper lag / rolling feature engineering (feeds LightGBM)
- Type-annotated throughout
- Structured logging instead of print()
"""
from __future__ import annotations

import logging
from pathlib import Path

import polars as pl
from pydantic import BaseModel, field_validator

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Schema validation
# ---------------------------------------------------------------------------

class RawTrainRow(BaseModel):
    Store: int
    DayOfWeek: int
    Date: str
    Sales: float
    Customers: int
    Open: int
    Promo: int
    StateHoliday: str
    SchoolHoliday: int

    @field_validator("Sales")
    @classmethod
    def sales_non_negative(cls, v: float) -> float:
        if v < 0:
            raise ValueError(f"Negative sales value: {v}")
        return v

    @field_validator("Open")
    @classmethod
    def open_binary(cls, v: int) -> int:
        if v not in (0, 1):
            raise ValueError(f"Open must be 0 or 1, got {v}")
        return v


def validate_sample(df: pl.DataFrame, n: int = 500) -> None:
    sample = df.sample(min(n, len(df)), seed=42).to_dicts()
    errors: list[str] = []
    for row in sample:
        # Cast Date to string for Pydantic if it's already a date object
        row["Date"] = str(row["Date"])
        # StateHoliday may come in as int 0 on closed days — cast to str
        row["StateHoliday"] = str(row["StateHoliday"])
        try:
            RawTrainRow(**row)
        except Exception as e:
            errors.append(str(e))
    if errors:
        raise ValueError(f"Data validation failed ({len(errors)} errors):\n" + "\n".join(errors[:5]))
    logger.info("Data validation passed on %d sample rows", len(sample))


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_raw(
    train_path: Path,
    store_path: Path | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame | None]:
    logger.info("Loading train data from %s", train_path)

    # FIX: StateHoliday contains "a","b","c","0" — must be read as string
    train = pl.read_csv(
        train_path,
        try_parse_dates=True,
        schema_overrides={"StateHoliday": pl.Utf8},
        infer_schema_length=10000,
    )

    # Ensure Date column is proper date type
    if "Date" in train.columns and train["Date"].dtype == pl.Utf8:
        train = train.with_columns(pl.col("Date").str.to_date("%Y-%m-%d"))

    validate_sample(train)

    store = None
    if store_path is not None:
        logger.info("Loading store metadata from %s", store_path)
        store = pl.read_csv(store_path)

    return train, store


# ---------------------------------------------------------------------------
# Core time series: daily aggregated sales
# ---------------------------------------------------------------------------

def build_daily_total_sales(train: pl.DataFrame, open_only: bool = True) -> pl.DataFrame:
    df = train.filter(pl.col("Open") == 1) if open_only else train
    daily = (
        df.group_by("Date")
        .agg(pl.col("Sales").sum().alias("Sales"))
        .sort("Date")
    )
    logger.info("Built daily sales series: %d rows, %s to %s",
                len(daily), daily["Date"].min(), daily["Date"].max())
    return daily


def build_daily_with_promo(train: pl.DataFrame, open_only: bool = True) -> pl.DataFrame:
    df = train.filter(pl.col("Open") == 1) if open_only else train
    daily_full = (
        df.group_by("Date")
        .agg([
            pl.col("Sales").sum().alias("Sales"),
            pl.col("Promo").sum().alias("Promo"),
            pl.col("Customers").sum().alias("Customers"),
        ])
        .sort("Date")
    )
    return daily_full


# ---------------------------------------------------------------------------
# Feature engineering for LightGBM / boosting models
# ---------------------------------------------------------------------------

def build_features(daily: pl.DataFrame) -> pl.DataFrame:
    df = daily.sort("Date").with_columns([
        pl.col("Date").dt.year().alias("year"),
        pl.col("Date").dt.month().alias("month"),
        pl.col("Date").dt.day().alias("day"),
        pl.col("Date").dt.weekday().alias("day_of_week"),
        pl.col("Date").dt.week().alias("week_of_year"),
        (pl.col("Date").dt.weekday() >= 5).cast(pl.Int8).alias("is_weekend"),
        pl.col("Date").dt.quarter().alias("quarter"),
        (pl.col("Date").cast(pl.Int64) // 86_400_000_000).alias("day_idx"),
    ])

    for lag in [1, 7, 14, 21, 28]:
        df = df.with_columns(
            pl.col("Sales").shift(lag).alias(f"lag_{lag}")
        )

    # FIX: Polars newer versions use window_size as keyword, not positional
    df = df.with_columns([
        pl.col("Sales").shift(1).rolling_mean(window_size=7).alias("roll_mean_7"),
        pl.col("Sales").shift(1).rolling_std(window_size=7).alias("roll_std_7"),
        pl.col("Sales").shift(1).rolling_mean(window_size=14).alias("roll_mean_14"),
        pl.col("Sales").shift(1).rolling_std(window_size=14).alias("roll_std_14"),
    ])

    df = df.drop_nulls(subset=[f"lag_{l}" for l in [1, 7, 14, 21, 28]])

    logger.info("Feature matrix shape: %d rows x %d columns", len(df), len(df.columns))
    return df


FEATURE_COLS = [
    "year", "month", "day", "day_of_week", "week_of_year",
    "is_weekend", "quarter", "day_idx",
    "lag_1", "lag_7", "lag_14", "lag_21", "lag_28",
    "roll_mean_7", "roll_std_7", "roll_mean_14", "roll_std_14",
]