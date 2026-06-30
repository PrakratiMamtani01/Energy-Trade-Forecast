from pathlib import Path

import pandas as pd

from config import CLEAN_PARQUET, DATA_DIR, TARGET_COL, DRIVER_COLS, OOS_START, OOS_END, CURVE_BLOCKS_CSV, CURVE_SIGNAL_CSV
from data_features import build_features
from data_modelling import walk_forward_validate
from data_curve import (
    block_frame,
    calibration_bias,
    build_signal,
)

FORWARD_IN = "data/fr/forward_quotes.csv"          # optional


def _load_forward() -> pd.DataFrame | None:
    p = Path(FORWARD_IN)
    if not p.exists():
        return None
    fwd = pd.read_csv(p, parse_dates=["period_start"])
    return fwd


def main() -> None:
    df = pd.read_parquet(CLEAN_PARQUET)

    X, y, _ = build_features(df, TARGET_COL, DRIVER_COLS)
    _, oos = walk_forward_validate(X, y, initial_train_days=365)

    # Calibration bias is estimated over the FULL walk-forward history
    bias = calibration_bias(oos, by_block=True)

    # curve view is taken over the locked OOS window only.
    window = oos.loc[OOS_START:OOS_END]

    forward = _load_forward()
    signals = []
    blocks_all = []
    for freq in ("W", "M"):
        blocks = block_frame(window, freq=freq)
        sig = build_signal(blocks, forward=forward, bias=bias)
        blocks_all.append(blocks)
        signals.append(sig)

    blocks_out = pd.concat(blocks_all, ignore_index=True)
    signal_out = pd.concat(signals, ignore_index=True)

    Path(DATA_DIR).mkdir(parents=True, exist_ok=True)
    blocks_out.to_csv(CURVE_BLOCKS_CSV, index=False)
    signal_out.to_csv(CURVE_SIGNAL_CSV, index=False)

    # Optional hourly submission over the same window.
    sub = window[["y_pred"]].copy()
    sub.index.name = "id"
    sub.to_csv("submission.csv")

    print(f"bias (de-bias correction): {bias}")
    print(f"wrote curve_blocks.csv  ({len(blocks_out)} block rows)")
    print(f"wrote curve_signal.csv  ({len(signal_out)} signal rows)")
    print(f"wrote submission.csv    ({len(sub)} hourly rows)")
    print(signal_out.to_string(index=False))


if __name__ == "__main__":
    main()