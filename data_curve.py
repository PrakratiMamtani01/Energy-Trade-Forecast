from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from config import LOCAL_TZ, PEAK_START_H, PEAK_END_H


VALUE_COLS = ("y_pred", "y_true", "y_baseline")


# --------------------------------------------------------------------------- #
# Runtime guards
# --------------------------------------------------------------------------- #
def _assert_utc_index(idx: pd.DatetimeIndex) -> None:
    """Curve aggregation assumes a tz-aware UTC index; fail loudly otherwise."""
    if not isinstance(idx, pd.DatetimeIndex) or idx.tz is None:
        raise ValueError("curve expects a tz-aware DatetimeIndex (UTC).")
    if str(idx.tz) not in ("UTC", "utc"):
        raise ValueError(f"curve expects a UTC index, got tz={idx.tz}.")


# --------------------------------------------------------------------------- #
# Local-time helpers (peak mask + delivery-period keys)
# --------------------------------------------------------------------------- #
def _local_naive(idx: pd.DatetimeIndex, tz: str = LOCAL_TZ) -> pd.DatetimeIndex:
    """UTC -> local wall-clock, tz-dropped. """
    return idx.tz_convert(tz).tz_localize(None)


def peak_mask(idx: pd.DatetimeIndex, tz: str = LOCAL_TZ) -> np.ndarray:
    """Boolean mask for EEX peak hours: Mon–Fri 08:00–20:00 local (holidays included)."""
    local = _local_naive(idx, tz)
    wd = local.weekday          # Mon=0 .. Sun=6
    h = local.hour
    return (wd < 5) & (h >= PEAK_START_H) & (h < PEAK_END_H)


def _period_key(idx: pd.DatetimeIndex, freq: str, tz: str = LOCAL_TZ) -> pd.PeriodIndex:
    """Delivery-period label in local time. freq 'W' = Mon–Sun week, 'M' = calendar month."""
    return _local_naive(idx, tz).to_period(freq)


# --------------------------------------------------------------------------- #
# Block aggregation: base / peak  ×  weekly / monthly
# --------------------------------------------------------------------------- #
def block_frame(
    oos: pd.DataFrame,
    freq: str,
    tz: str = LOCAL_TZ,
    value_cols: Iterable[str] = VALUE_COLS,
) -> pd.DataFrame:
    """
    Aggregate hourly oos into baseload and peak block means per delivery period.
    Only value_cols present in `oos` are aggregated (so it works for a live
    forecast frame that has y_pred but no y_true).
    """
    _assert_utc_index(oos.index)
    cols = [c for c in value_cols if c in oos.columns]
    if not cols:
        raise ValueError(f"none of {tuple(value_cols)} found in oos columns.")

    work = oos[cols].copy()
    work["_period"] = _period_key(oos.index, freq, tz)
    pk = peak_mask(oos.index, tz)

    blocks = {"base": np.ones(len(work), dtype=bool), "peak": pk}
    out = []
    for block, mask in blocks.items():
        sub = work[mask]
        if sub.empty:
            continue
        means = sub.groupby("_period")[cols].mean()
        n = sub.groupby("_period").size().rename("n_hours")
        part = means.join(n).reset_index()
        part.insert(0, "block", block)
        part.insert(0, "freq", freq)
        out.append(part)

    res = pd.concat(out, ignore_index=True)
    res = res.rename(columns={c: f"mean_{c.replace('y_', '')}" for c in cols})
    res["period_start"] = res["_period"].dt.start_time
    res = res.drop(columns="_period")
    sort_keys = ["freq", "block", "period_start"]
    return res.sort_values(sort_keys).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# Risk-premium / calibration proxy
# --------------------------------------------------------------------------- #
def calibration_bias(
    oos: pd.DataFrame,
    by_block: bool = True,
    tz: str = LOCAL_TZ,
):
    """
    Signed mean error (y_true - y_pred) over history: the de-bias correction to
    add to a point forecast. Stands in as a risk-premium proxy when no forward
    price is available. Returns {'base':..,'peak':..} if by_block else a scalar.
    """
    err = (oos["y_true"] - oos["y_pred"]).to_numpy()
    if not by_block:
        return float(np.nanmean(err))
    pk = peak_mask(oos.index, tz)
    return {
        "base": float(np.nanmean(err)),
        "peak": float(np.nanmean(err[pk])),
    }


# --------------------------------------------------------------------------- #
# Signal: fair value vs forward
# --------------------------------------------------------------------------- #
def build_signal(
    block_df: pd.DataFrame,
    forward: pd.DataFrame | None = None,
    bias: Mapping[str, float] | float = 0.0,
) -> pd.DataFrame:
    """
    fair_value = mean_pred + bias. If `forward` is given, compute dislocation = forward - fair_value
    (>0 forward rich -> sell).
    """
    df = block_df.copy()
    if isinstance(bias, Mapping):
        df["bias"] = df["block"].map(bias).astype(float)
    else:
        df["bias"] = float(bias)
    df["fair_value"] = df["mean_pred"] + df["bias"]

    if forward is None:
        df["forward_price"] = np.nan
        df["dislocation"] = np.nan
        df["view"] = "level only (no forward)"
        return df

    keys = ["freq", "block", "period_start"]
    df = df.merge(forward[keys + ["forward_price"]], on=keys, how="left")
    df["dislocation"] = df["forward_price"] - df["fair_value"]
    df["view"] = np.where(
        df["dislocation"].isna(), "no forward",
        np.where(df["dislocation"] > 0, "sell forward (rich)", "buy forward (cheap)"),
    )
    return df