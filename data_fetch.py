import os
import logging
from datetime import datetime, timezone

import pandas as pd

from client import build_dataset, coverage_summary
from config import DATA_DIR, COVERAGE_CSV

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("pull")

# --- configure the pull window here --------------------------------------- #
START = datetime(2015, 1, 1, tzinfo=timezone.utc)
END   = datetime(2026, 6, 1, tzinfo=timezone.utc)
CHECKPOINT_DIR = os.path.join(DATA_DIR, "checkpoints")
# -------------------------------------------------------------------------- #
def year_window(year: int):
    """This year's [start, end), clipped to the global [START, END) window."""
    start = max(datetime(year, 1, 1, tzinfo=timezone.utc), START)
    end   = min(datetime(year + 1, 1, 1, tzinfo=timezone.utc), END)
    return start, end

def _save(df: pd.DataFrame, path_no_ext: str) -> str:
    """Write parquet if pyarrow is available (compact, keeps tz), else csv."""
    try:
        path = path_no_ext + ".parquet"
        df.to_parquet(path)
        return path
    except Exception as exc:  # pyarrow/fastparquet missing
        log.warning("parquet unavailable (%s); falling back to csv", exc)
        path = path_no_ext + ".csv"
        df.to_csv(path)
        return path


def _load_checkpoint(path_no_ext: str) -> pd.DataFrame | None:
    for ext, reader in ((".parquet", pd.read_parquet), (".csv", pd.read_csv)):
        path = path_no_ext + ext
        if os.path.exists(path):
            df = reader(path)
            if ext == ".csv":  # csv loses the index + tz on round-trip
                df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
                df = df.set_index("timestamp_utc")
            return df
    return None


def pull_year(year: int):
    start, end = year_window(year)
    if start >= end:
        return None 
    cp = os.path.join(CHECKPOINT_DIR, f"fr_{start:%Y%m%d}_{end:%Y%m%d}")
    existing = _load_checkpoint(cp)
    if existing is not None:
        log.info("year %d: checkpoint found, skipping fetch (%d rows)", year, len(existing))
        return existing

    log.info("year %d: fetching %s .. %s", year, start.date(), end.date())
    df = build_dataset(start, end)
    saved = _save(df, cp)
    log.info("year %d: saved %s (%d rows)", year, saved, len(df))
    return df


def main() -> None:
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)
    
    frames = []
    for year in range(START.year, END.year + 1):
        df = pull_year(year)
        if df is not None:
            frames.append(df)

    full = pd.concat(frames).sort_index()
    # Year boundaries are [Jan1 00:00, NextJan1 00:00) so they abut without
    # overlap; this dedupe is purely defensive.
    full = full[~full.index.duplicated(keep="first")]

    final = _save(full, os.path.join(DATA_DIR, "fr_da_dataset"))

    summary = coverage_summary(full)
    summary.to_csv(os.path.join(COVERAGE_CSV, "fr_coverage.csv"), index=False)

    print(f"\nfinal dataset: {final}")
    print(f"rows: {len(full):,}   span: {full.index.min()} .. {full.index.max()}")
    print("\ncoverage:")
    print(summary.to_string(index=False))

    # quick continuity check: any holes vs a perfect hourly grid?
    perfect = pd.date_range(full.index.min(), full.index.max(),
                            freq="h", tz="UTC")
    gaps = perfect.difference(full.index)
    print(f"\nabsent hourly rows vs perfect grid: {len(gaps)}")
    if len(gaps):
        print("  first few:", list(gaps[:5]))


if __name__ == "__main__":
    main()