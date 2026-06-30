import os
import json
from datetime import date

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import TARGET_COL, LOCAL_TZ, DATASET_PARQUET, CLEAN_PARQUET, QA_DIR

DROP_COLS = ["wind_offshore_fc_mw"]
MAX_INTERP_GAP_H = 6  

## filtering invalid values
DOMAIN_BOUNDS = {
    "da_price_eur_mwh":    (-500.0, 4000.0), 
    "load_fc_mw":          (0.0, 120000.0),
    "solar_fc_mw":         (0.0, 25000.0),
    "wind_onshore_fc_mw":  (0.0, 30000.0),
    "wind_offshore_fc_mw": (0.0, 5000.0),
}


# --------------------------------------------------------------------------- #
# load
# --------------------------------------------------------------------------- #
def load_dataset(path: str) -> pd.DataFrame:
    if path.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        df = pd.read_csv(path)
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)
        df = df.set_index("timestamp_utc")
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    return df.sort_index()


# --------------------------------------------------------------------------- #
# 1. index integrity
# --------------------------------------------------------------------------- #
def check_index_integrity(df: pd.DataFrame) -> dict:
    idx = df.index
    perfect = pd.date_range(idx.min(), idx.max(), freq="h", tz="UTC")
    absent = perfect.difference(idx)
    return {
        "tz": str(idx.tz),
        "is_utc": str(idx.tz) == "UTC",
        "monotonic_increasing": bool(idx.is_monotonic_increasing),
        "n_rows": int(len(idx)),
        "expected_rows_perfect_grid": int(len(perfect)),
        "n_duplicate_timestamps": int(idx.duplicated().sum()),
        "n_absent_rows_vs_grid": int(len(absent)),
        "absent_examples": [str(t) for t in absent[:5]],
        "span": [str(idx.min()), str(idx.max())],
    }


# --------------------------------------------------------------------------- #
# 2. missingness
# --------------------------------------------------------------------------- #
def check_missingness(df: pd.DataFrame) -> dict:
    total = len(df)
    per_col = {c: {"missing": int(df[c].isna().sum()),
                   "missing_pct": round(float(df[c].isna().mean() * 100), 4)}
               for c in df.columns}
    by_year = (df.isna().groupby(df.index.year).mean() * 100).round(3)
    return {
        "total_rows": total,
        "per_column": per_col,
        "by_year_pct": {int(y): row.to_dict() for y, row in by_year.iterrows()},
    }


# --------------------------------------------------------------------------- #
# 3. duplicates
# --------------------------------------------------------------------------- #
def check_duplicates(df) -> dict:
    return {
        "duplicate_timestamps": int(df.index.duplicated().sum()),
        "fully_duplicate_rows": int(df.duplicated().sum()),
    }


# --------------------------------------------------------------------------- #
# 4. outliers  (errors vs review; negative prices are NOT errors)
# --------------------------------------------------------------------------- #
def _robust_z_extremes(s, thresh: float = 10.0) -> int:
    """Count points whose modified z-score (median/MAD) exceeds thresh.
    These are flagged for REVIEW, never auto-removed."""
    s = s.dropna()
    med = s.median()
    mad = (s - med).abs().median()
    if mad == 0:
        return 0
    mz = 0.6745 * (s - med).abs() / mad
    return int((mz > thresh).sum())


def check_outliers(df: pd.DataFrame) -> dict:
    out = {}
    for c, (lo, hi) in DOMAIN_BOUNDS.items():
        if c not in df.columns:
            continue
        s = df[c].dropna()
        entry = {
            "min": float(s.min()),
            "max": float(s.max()),
            "hard_below_min_ERROR": int((s < lo).sum()),
            "hard_above_max_ERROR": int((s > hi).sum()),
            "statistical_extremes_REVIEW": _robust_z_extremes(s),
        }
        if c == TARGET_COL:
            neg = int((s < 0).sum())
            entry["negative_count"] = neg
            entry["negative_pct"] = round(neg / len(s) * 100, 3)
            entry["note"] = ("negative prices are legitimate market signal "
                             "(low demand + high RES); not anomalies, never removed")
        out[c] = entry
    return out


# --------------------------------------------------------------------------- #
# 5. coverage by year
# --------------------------------------------------------------------------- #
def coverage_by_time(df):
    present = (1 - df.isna().groupby(df.index.year).mean()) * 100
    present.index.name = "year"
    return present.round(2)


# --------------------------------------------------------------------------- #
# DST verification -- the positive proof
# --------------------------------------------------------------------------- #
def _local_day_hours(df: pd.DataFrame, tz: str = LOCAL_TZ):
    """Hours-per-LOCAL-day on a de-duplicated index, plus the boundary dates.

    Duplicate timestamps are a separate QA category, so we drop them here to
    keep the DST shape clean. The first and last local calendar days are partial
    purely from the UTC<->local offset (e.g. 2015-01-01 00:00 UTC = 01:00 Paris),
    so they are returned separately and excluded from the DST verdict.
    """
    idx = df.index
    uniq = idx[~idx.duplicated()]
    local_dates = pd.Index(uniq.tz_convert(tz).date)
    counts = local_dates.value_counts()
    boundary = {local_dates.min(), local_dates.max()}
    return counts, boundary


def verify_dst(df: pd.DataFrame, tz: str = LOCAL_TZ) -> dict:
    idx = df.index
    counts, boundary = _local_day_hours(df, tz)
    interior = counts[~counts.index.isin(boundary)]

    short_days = sorted(d for d, c in interior.items() if c == 23)   # spring fwd
    long_days = sorted(d for d, c in interior.items() if c == 25)    # fall back
    anomalies = sorted(d for d, c in interior.items() if c not in (23, 24, 25))

    short_all_march = all(d.month == 3 for d in short_days)
    long_all_october = all(d.month == 10 for d in long_days)

    return {
        "utc_duplicate_timestamps": int(idx.duplicated().sum()),
        "n_spring_forward_days_23h": len(short_days),
        "n_fall_back_days_25h": len(long_days),
        "spring_days_all_in_march": short_all_march,
        "fall_days_all_in_october": long_all_october,
        "spring_examples": [str(d) for d in short_days[:3]],
        "fall_examples": [str(d) for d in long_days[:3]],
        "interior_days_with_unexpected_hour_count": [str(d) for d in anomalies],
        "boundary_local_days_excluded": [str(d) for d in sorted(boundary)],
        "verdict_dst_correct": bool(
            short_all_march and long_all_october
            and len(short_days) > 0 and len(long_days) > 0
            and len(anomalies) == 0
        ),
        "note": ("stored in UTC, so the grid has no gaps/dupes; the only 23h/25h "
                 "LOCAL days are DST Sundays, proving the timeline is physically "
                 "correct. Naive-local storage would instead show duplicate Oct "
                 "02:00 hours and a missing Mar 02:00 hour. Duplicate timestamps "
                 "are reported under 'duplicates'; boundary partial days excluded."),
    }


# --------------------------------------------------------------------------- #
# figures
# --------------------------------------------------------------------------- #
def make_figures(df: pd.DataFrame, coverage: pd.DataFrame,
                 outdir: str) -> list[str]:
    paths = []

    # Figure 1: coverage heatmap (year x field)
    fig, ax = plt.subplots(figsize=(8, 0.5 * len(coverage) + 2))
    data = coverage.values
    im = ax.imshow(data, aspect="auto", cmap="RdYlGn", vmin=0, vmax=100)
    ax.set_xticks(range(len(coverage.columns)))
    ax.set_xticklabels(coverage.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(coverage.index)))
    ax.set_yticklabels(coverage.index)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            ax.text(j, i, f"{data[i, j]:.0f}", ha="center", va="center",
                    fontsize=7, color="black")
    ax.set_title("Coverage by field and year (% present)")
    fig.colorbar(im, ax=ax, label="% present")
    fig.tight_layout()
    p1 = os.path.join(outdir, "fig_coverage.png")
    fig.savefig(p1, dpi=120)
    plt.close(fig)
    paths.append(p1)

    # Figure 2: DST diagnostic -- hours per LOCAL day over time
    counts, boundary = _local_day_hours(df, LOCAL_TZ)
    counts = counts[~counts.index.isin(boundary)]
    hpd = counts.sort_index()
    hpd.index = pd.to_datetime(list(hpd.index))
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(hpd.index, hpd.values, lw=0.4, color="0.6")
    ax.scatter(hpd.index[hpd.values == 23], hpd.values[hpd.values == 23],
               color="tab:blue", s=18, label="23h spring-forward", zorder=3)
    ax.scatter(hpd.index[hpd.values == 25], hpd.values[hpd.values == 25],
               color="tab:red", s=18, label="25h fall-back", zorder=3)
    ax.set_ylim(22.5, 25.5)
    ax.set_ylabel("hours per local day")
    ax.set_title("DST proof: local days are 24h except DST Sundays "
                 "(UTC grid stays clean)")
    ax.legend(loc="center left", fontsize=8)
    fig.tight_layout()
    p2 = os.path.join(outdir, "fig_dst.png")
    fig.savefig(p2, dpi=120)
    plt.close(fig)
    paths.append(p2)

    return paths


# --------------------------------------------------------------------------- #
# orchestration
# --------------------------------------------------------------------------- #
def run_pipeline(path: str = DATASET_PARQUET,
                 outdir: str = QA_DIR,
                 clean_out: str = CLEAN_PARQUET) -> tuple[dict, dict, pd.DataFrame]:
    os.makedirs(outdir, exist_ok=True)
    df = load_dataset(path)

    # --- QA on the raw frame ---
    coverage = coverage_by_time(df)
    coverage.to_csv(os.path.join(outdir, "qa_coverage.csv"))
    report = {
        "source": path,
        "index_integrity": check_index_integrity(df),
        "missingness": check_missingness(df),
        "duplicates": check_duplicates(df),
        "outliers": check_outliers(df),
        "dst": verify_dst(df),
    }
    report["figures"] = make_figures(df, coverage, outdir)
    with open(os.path.join(outdir, "qa_report.json"), "w") as fh:
        json.dump(report, fh, indent=2, default=str)

    # --- clean -> modeling-ready frame ---
    clean, clean_report = clean_dataset(df)
    os.makedirs(os.path.dirname(clean_out), exist_ok=True)
    clean.to_parquet(clean_out)
    with open(os.path.join(outdir, "clean_report.json"), "w") as fh:
        json.dump(clean_report, fh, indent=2, default=str)

    return report, clean_report, clean


def _print_summary(r: dict) -> None:
    ii = r["index_integrity"]
    print(f"rows {ii['n_rows']:,} / grid {ii['expected_rows_perfect_grid']:,} | "
          f"UTC={ii['is_utc']} monotonic={ii['monotonic_increasing']} | "
          f"dup_ts={ii['n_duplicate_timestamps']} absent={ii['n_absent_rows_vs_grid']}")
    print(f"duplicates: ts={r['duplicates']['duplicate_timestamps']} "
          f"rows={r['duplicates']['fully_duplicate_rows']}")
    d = r["dst"]
    print(f"DST correct={d['verdict_dst_correct']} | "
          f"23h_days={d['n_spring_forward_days_23h']} (March={d['spring_days_all_in_march']}) "
          f"25h_days={d['n_fall_back_days_25h']} (Oct={d['fall_days_all_in_october']})")
    print("outliers (hard ERROR counts):")
    for c, e in r["outliers"].items():
        extra = f" neg={e['negative_count']}({e['negative_pct']}%)" if "negative_count" in e else ""
        print(f"  {c:22s} <min:{e['hard_below_min_ERROR']:>4} >max:{e['hard_above_max_ERROR']:>4} "
              f"range[{e['min']:.1f},{e['max']:.1f}]{extra}")
        
def _print_clean_summary(c: dict) -> None:
    print("clean:")
    print(f"  dropped cols: {c['columns_dropped']}")
    print(f"  rows {c['rows_in']:,} -> {c['rows_out']:,} "
          f"(NaN-price dropped={c['rows_dropped_nan_price']:,})")
    interp = {k: v for k, v in c['driver_gaps_interpolated'].items() if v}
    print(f"  gaps interpolated (<= {MAX_INTERP_GAP_H}h): {interp or 'none'}")
    rem = c.get('driver_nan_remaining', {})
    print(f"  driver NaN remaining (review): {rem or 'none'}")
        
# --------------------------------------------------------------------------- #
# cleaning  ->  modeling-ready frame
# --------------------------------------------------------------------------- #
def clean_dataset(df, max_gap_h: int = MAX_INTERP_GAP_H):
    df = df.copy()
    report = {"rows_in": len(df)}

    # 1. drop structurally-absent columns
    dropped = [c for c in DROP_COLS if c in df.columns]
    df = df.drop(columns=dropped)
    report["columns_dropped"] = dropped

    # 2. interpolate small interior gaps in drivers (still on the perfect grid)
    drivers = [c for c in df.columns if c != TARGET_COL]
    nan_before = df[drivers].isna().sum()
    df[drivers] = df[drivers].interpolate(
        method="time", limit=max_gap_h, limit_area="inside"
    )
    nan_after = df[drivers].isna().sum()
    report["driver_gaps_interpolated"] = {
        c: int(nan_before[c] - nan_after[c]) for c in drivers
    }
    report["driver_nan_remaining"] = {
        c: int(nan_after[c]) for c in drivers if nan_after[c] > 0
    }

    # 3. drop rows with no price target
    n = len(df)
    df = df[df[TARGET_COL].notna()]
    report["rows_dropped_nan_price"] = n - len(df)
    report["rows_out"] = len(df)
    return df, report

if __name__ == "__main__":
    report, clean_report, _ = run_pipeline()
    _print_summary(report)
    _print_clean_summary(clean_report)
    print(f"\nwrote: {QA_DIR}/qa_report.json, clean_report.json, qa_coverage.csv, "
          f"figs | {CLEAN_PARQUET}")