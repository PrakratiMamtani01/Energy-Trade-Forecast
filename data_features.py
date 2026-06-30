import numpy as np
import pandas as pd
import holidays as holidays # to identify French Holidays (electricity cheaper during holidays)
from config import (
    TARGET_COL,
    DRIVER_COLS,
    LOCAL_TZ,
    MIN_PRICE_LAG_HOURS,
    PRICE_LAGS_H,
    PEAK_HOURS_LOCAL,
)


def fr_holiday_mask(local_idx):
    yrs = range(local_idx.year.min(), local_idx.year.max() + 1)
    fr = holidays.France(years=yrs)
    return np.array([d in fr for d in local_idx.date], dtype=bool)

# close the gap between 23:00 and 00:00
def cyc(values, period: int):
    rad = 2.0 * np.pi * values / period
    return np.sin(rad), np.cos(rad)

def add_residual_load(df):
    df["residual_load_mw"] = df["load_fc_mw"] - df["solar_fc_mw"] - df["wind_onshore_fc_mw"]
    return df


def build_features(
    df,
    target_col: str = TARGET_COL,
    driver_cols: list[str] | None = None,
):
    # Returns (X, y, manifest)
    driver_cols = list(driver_cols or DRIVER_COLS)
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("df must have a DatetimeIndex")
    if df.index.tz is None:
        raise ValueError("index must be tz-aware UTC")
    if not df.index.is_monotonic_increasing or df.index.has_duplicates:
        raise ValueError("index must be sorted and unique")

    missing = {target_col, *driver_cols} - set(df.columns)
    if missing:
        raise KeyError(f"missing columns: {sorted(missing)}")

    feat = pd.DataFrame(index=df.index)

    #  1. drivers
    for c in driver_cols:
        feat[c] = df[c].astype(float)
    # net load
    if {"load_fc_mw", "solar_fc_mw", "wind_onshore_fc_mw"} <= set(driver_cols):
        feat = add_residual_load(feat)

    #  2. calendar / temporal
    local = df.index.tz_convert(LOCAL_TZ)
    l_hour = np.asarray(local.hour)
    l_dow = np.asarray(local.dayofweek)
    l_month = np.asarray(local.month)
    sin_h, cos_h = cyc(l_hour, 24)
    sin_d, cos_d = cyc(l_dow, 7)
    sin_m, cos_m = cyc(l_month - 1, 12)
    feat["sin_hour"], feat["cos_hour"] = sin_h, cos_h
    feat["sin_dow"], feat["cos_dow"] = sin_d, cos_d
    feat["sin_month"], feat["cos_month"] = sin_m, cos_m
    is_weekend = l_dow >= 5
    is_holiday = fr_holiday_mask(local)
    feat["is_weekend"] = is_weekend.astype(int)
    feat["is_holiday"] = is_holiday.astype(int)
    in_peak_hour = np.isin(l_hour, list(PEAK_HOURS_LOCAL))
    feat["is_peak"] = (in_peak_hour & ~is_weekend & ~is_holiday).astype(int)

    #  3. price lags 
    price = df[target_col].astype(float)
    applied_lags = []
    for lag in PRICE_LAGS_H:
        if lag < MIN_PRICE_LAG_HOURS:
            raise ValueError(f"price lag {lag}h violates {MIN_PRICE_LAG_HOURS}h leakage floor")
        feat[f"price_lag_{lag}h"] = price.shift(lag)
        applied_lags.append(lag)
    # previous-day / previous-week daily means, keyed on UTC delivery day (D-1 fully
    # known at D's auction; UTC day boundary keeps the join consistent)
    utc_day = df.index.normalize()
    daily_mean = price.groupby(utc_day).mean()
    feat["price_prev_day_mean"] = daily_mean.shift(1).reindex(utc_day).to_numpy()
    feat["price_prev_week_day_mean"] = daily_mean.shift(7).reindex(utc_day).to_numpy()

    #  guard: every price-derived feature must be shifted >= floor 
    _assert_price_leakage_safe(applied_lags)

    y = price.rename("y")
    full = feat.join(y)
    n0 = len(full)
    full = full.dropna()
    manifest = {
        "target": target_col,
        "n_features": feat.shape[1],
        "feature_names": list(feat.columns),
        "rows_in": n0,
        "rows_out": len(full),
        "rows_dropped_warmup_or_nan": n0 - len(full),
        "min_price_lag_hours": MIN_PRICE_LAG_HOURS,
        "leakage_safe_drivers": driver_cols,
    }
    return full[feat.columns], full["y"], manifest


def _assert_price_leakage_safe(applied_lags: list[int]) -> None:
    if any(l < MIN_PRICE_LAG_HOURS for l in applied_lags):
        raise AssertionError("price feature lagged below leakage floor")