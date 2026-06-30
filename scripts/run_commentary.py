import datetime as dt
import json
from pathlib import Path
from typing import List, Tuple
import os
import pandas as pd


from data_commentary import (
    BlockMetrics,
    Commentary,
    DayCommentaryInput,
    build_chain,
    generate_commentary,
    render_human,
)
from config import DRIVER_COLS, OOS_START, OOS_END
from data_curve import block_frame
from data_features import add_residual_load

# ----------------------------------------------------------------------------
# Run config
# ----------------------------------------------------------------------------
DEMO = False                                   # True -> synthetic; False -> real frames
SIGNAL_PATH = "data/fr/curve_signal.csv"       # self-contained (superset of curve_blocks)
CLEAN_PATH = "data/fr/fr_da_clean.parquet"     # UTC hourly clean drivers (spans OOS)
OUT_DIR = "artifacts/commentary"
MODEL = "gemini-2.5-flash"  


# Optional global skill context shown on every note (from Stage 3). Empty -> omit.
SKILL_CONTEXT: dict = {}                        # e.g. {"oos_mae": 14.8, "skill_pct": 37.0}

SIGNAL_COLS = {
    "freq": "freq",
    "block": "block",            # values: 'base' / 'peak'
    "period": "period_start",
    "n_hours": "n_hours",
    "mean_pred": "mean_pred",
    "fair_value": "fair_value",
    "forward_price": "forward_price",
    "dislocation": "dislocation",
    "direction": "view",
}

# block_frame renames value cols to "mean_<col without y_>"; map back to driver keys.
DRIVER_OUT = {f"mean_{c}": c for c in DRIVER_COLS}
DRIVER_OUT["mean_residual_load_mw"] = "residual_load_mw"


# ----------------------------------------------------------------------------
# Logging
# ----------------------------------------------------------------------------


def log_event(path: Path, *, day: DayCommentaryInput, model: str, c: Commentary) -> None:
    record = {
        "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
        "date": c.date,
        "model": model,
        "prompt": render_human(day),
        "raw_response": c.raw,
        "final_text": c.text,
        "attempts": c.attempts,
        "grounded": c.grounded,
        "rejected": c.rejected,
        "extracted_numbers": c.extracted,
        "ungrounded_numbers": c.ungrounded,
        "error": c.error,
    }
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


# ----------------------------------------------------------------------------
# Driver block construction (reuses block_frame + add_residual_load)
# ----------------------------------------------------------------------------


def load_oos_clean():
    """OOS slice of the clean hourly frame, with residual_load_mw attached."""

    clean = pd.read_parquet(CLEAN_PATH)
    if not isinstance(clean.index, pd.DatetimeIndex):
        raise TypeError("fr_da_clean must have a DatetimeIndex (UTC)")
    if clean.index.tz is None:
        clean.index = clean.index.tz_localize("UTC")

    start = pd.Timestamp(OOS_START, tz="UTC")
    end = pd.Timestamp(OOS_END, tz="UTC")
    oos = clean.loc[start:end, list(DRIVER_COLS)].copy()
    return add_residual_load(oos)  # single source of truth for residual load


def driver_blocks(oos, freqs: List[str]):
    """Per (freq, block, period_start) driver means via the Stage-4 block_frame."""

    value_cols = list(DRIVER_COLS) + ["residual_load_mw"]
    frames = [block_frame(oos, f, value_cols=value_cols) for f in freqs]
    db = pd.concat(frames, ignore_index=True)
    return db.rename(columns={"period_start": "period"})


# ----------------------------------------------------------------------------
# Period-input construction (real data)
# ----------------------------------------------------------------------------

def _to_block(name: str, row) -> BlockMetrics:

    drivers = {
        dst: round(float(row[src]), 1)
        for src, dst in DRIVER_OUT.items()
        if src in row and pd.notna(row[src])
    }
    fwd = row.get("forward_price")
    fwd = None if fwd is None or pd.isna(fwd) else float(fwd)
    disl = row.get("dislocation")
    disl = None if disl is None or pd.isna(disl) else float(disl)
    return BlockMetrics(
        name=name,
        mean_pred=float(row["mean_pred"]),
        fair_value=float(row["fair_value"]),
        direction=str(row["direction"]),
        dislocation=disl,
        forward_price=fwd,
        drivers=drivers,
    )


def build_period_inputs() -> Tuple[List[DayCommentaryInput], List[str]]:

    sig = pd.read_csv(SIGNAL_PATH).rename(columns={v: k for k, v in SIGNAL_COLS.items()})
    sig["period"] = pd.to_datetime(sig["period"])
    sig["block"] = sig["block"].astype(str).str.lower()

    freqs = sorted(sig["freq"].unique())
    oos = load_oos_clean()
    db = driver_blocks(oos, freqs)
    db["period"] = pd.to_datetime(db["period"])
    db["block"] = db["block"].astype(str).str.lower()

    merged = sig.merge(
        db, on=["freq", "block", "period"], how="inner", suffixes=("", "_drv")
    )

    # Alignment check: driver block hours must equal the price block hours, else
    # the means cover a different (e.g. unclipped) window. Drop + warn rather
    # than silently average the wrong hours.
    warnings: List[str] = []
    bad = merged["n_hours"] != merged["n_hours_drv"]
    for _, r in merged[bad].iterrows():
        warnings.append(
            f"n_hours mismatch {r['freq']}/{r['block']} {r['period'].date()}: "
            f"signal={r['n_hours']} driver={r['n_hours_drv']} -> dropped"
        )
    merged = merged[~bad]

    out: List[DayCommentaryInput] = []
    for (freq, period), g in merged.groupby(["freq", "period"]):
        blocks = {str(r["block"]).lower(): r for _, r in g.iterrows()}
        if "base" not in blocks or "peak" not in blocks:
            continue
        out.append(
            DayCommentaryInput(
                date=str(period.date()),
                period_label=f"{freq} block, start {period.date()}",
                base=_to_block("base", blocks["base"]),
                peak=_to_block("peak", blocks["peak"]),
                skill=dict(SKILL_CONTEXT),
            )
        )
    return out, warnings


# ----------------------------------------------------------------------------
# Synthetic demo data
# ----------------------------------------------------------------------------


def demo_period_inputs() -> List[DayCommentaryInput]:
    return [
        DayCommentaryInput(
            date="2026-04-06",
            period_label="W block, start 2026-04-06",
            base=BlockMetrics(
                "base", 58.40, 61.20, "long", dislocation=+3.10, forward_price=58.10,
                drivers={"residual_load_mw": 41200.0, "load_fc_mw": 52800.0,
                         "solar_fc_mw": 6100.0, "wind_onshore_fc_mw": 5500.0},
            ),
            peak=BlockMetrics(
                "peak", 72.10, 70.50, "short", dislocation=-1.60, forward_price=72.10,
                drivers={"residual_load_mw": 47300.0, "load_fc_mw": 58900.0,
                         "solar_fc_mw": 9200.0, "wind_onshore_fc_mw": 5100.0},
            ),
            skill={"oos_mae": 14.8, "skill_pct": 37.0},
        ),
        DayCommentaryInput(
            date="2026-04-13",
            period_label="W block, start 2026-04-13",
            base=BlockMetrics(
                "base", 49.90, 49.10, "level only (no forward)",
                drivers={"residual_load_mw": 38750.0, "load_fc_mw": 51100.0,
                         "solar_fc_mw": 8900.0, "wind_onshore_fc_mw": 7200.0},
            ),
            peak=BlockMetrics(
                "peak", 64.30, 67.80, "level only (no forward)",
                drivers={"residual_load_mw": 44100.0, "load_fc_mw": 57000.0,
                         "solar_fc_mw": 11800.0, "wind_onshore_fc_mw": 6600.0},
            ),
            skill={"oos_mae": 14.8, "skill_pct": 37.0},
        ),
    ]


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------


def main() -> None:
    if DEMO:
        days, warnings = demo_period_inputs(), []
    else:
        days, warnings = build_period_inputs()

    out_dir = Path(OUT_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "commentary_log.jsonl"
    md_path = out_dir / "commentary.md"
    log_path.unlink(missing_ok=True)

    for w in warnings:
        print("WARN:", w)

    chain, model = build_chain(model=MODEL)

    notes: List[str] = ["# Daily driver commentary\n"]
    n_rejected = 0
    for day in days:
        c = generate_commentary(day, chain)
        log_event(log_path, day=day, model=model, c=c)
        tag = ""
        if c.rejected:
            n_rejected += 1
            tag = "  _(LLM output rejected — deterministic fallback used)_"
        notes.append(f"## {c.date} — {day.period_label}{tag}\n\n{c.text}\n")
        print(f"{c.date} ({day.period_label}): grounded={c.grounded} "
              f"rejected={c.rejected} attempts={c.attempts} ungrounded={c.ungrounded}")

    md_path.write_text("\n".join(notes), encoding="utf-8")
    print(f"\nWrote {md_path} and {log_path}  "
          f"({n_rejected}/{len(days)} rejected, {len(warnings)} periods dropped)")


if __name__ == "__main__":
    main()