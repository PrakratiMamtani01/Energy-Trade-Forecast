# Energy Trade Forecasting

**French Day-Ahead power fair-value forecasting → prompt curve views**

A reproducible pipeline that ingests public ENTSO-E data for the French bidding
zone, forecasts hourly Day-Ahead (DA) prices with leakage-safe fundamentals,
aggregates the forecast into standardised baseload/peak block views aligned to
EEX/EPEX forward conventions, and generates grounded driver commentary with an
LLM. All inputs are free and public; no synthetic or paid data is used.

Market: **France (BZN|FR, EIC `10YFR-RTE------C`)**. Chosen for single-zone
clarity, clean fundamental attribution, liquid forward curves, and an
analytically interesting nuclear-dominated supply stack.

---

## Repository structure

```
cobblestone_energy/
├── config.py                 # single source of truth for shared constants
├── run_all.py                # end-to-end orchestrator (chains all stages)
├── requirements.txt
├── README.md
├── .env                      # API keys — NOT committed (see .gitignore)
├── src/                      # definition-only modules: pure functions, no I/O
│   ├── ingest.py             # Stage 1: ENTSO-E fetch + XML parse + clean
│   ├── features.py           # Stage 2: leakage-safe feature engineering
│   ├── modelling.py          # Stage 3: walk-forward HGBR + baseline
│   ├── data_curve.py         # Stage 4: block aggregation → fair value / signal
│   └── data_commentary.py    # Stage 5: LangChain + Gemini grounded commentary
├── scripts/                  # orchestration + I/O wrappers (no argparse)
│   ├── run_ingest.py
│   ├── run_features.py
│   ├── run_modelling.py
│   ├── run_curve.py
│   └── run_commentary.py
└── data/                     # generated artifacts (parquet / csv / json / md)
    ├── fr_da_clean.parquet   # cleaned, UTC-indexed prices + drivers
    ├── dataset.parquet       # engineered feature matrix
    ├── curve_signal.csv      # block-level fair value + trading view
    ├── curve_blocks.csv      # block membership / hour accounting
    ├── metrics.json          # pooled OOS metrics
    ├── metrics_by_year.csv   # within-year metrics
    └── commentary.{jsonl,md} # LLM logs + rendered commentary
```

The architecture is strictly layered: `src/` holds pure functions with no I/O,
`scripts/` performs orchestration and file reads/writes, and every shared
constant is imported from `config.py` (no redundant definitions).

---

## Prerequisites

- Python **3.10+**
- An **ENTSO-E Transparency Platform** API security token (free)
- A **Google AI (Gemini)** API key (free tier is sufficient) — only required for
  Stage 5 commentary; the first four stages run without it.

### Getting an ENTSO-E token

1. Register a free account at the ENTSO-E Transparency Platform.
2. Request RESTful API access (email transparency@entsoe.eu from your registered
   address asking for Web API access).
3. Copy the security token from your account settings once granted.

### Getting a Gemini key

Create a key in Google AI Studio. The pipeline uses `gemini-2.5-flash`.

---

## Setup

```bash
# 1. Clone / unzip, then enter the project
cd cobblestone_energy

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Create a .env file in the project root (names must match what the
#    code reads — see config.py / data_commentary.py)
cat > .env <<'EOF'
ENTSOE_API_KEY=your_entsoe_security_token_here
GOOGLE_API_KEY=your_gemini_api_key_here
EOF
```

`.env` is loaded via `load_dotenv()` and must **never** be committed. Keys are
read from the environment only.

---

## Running the pipeline

### Full run (recommended)

```bash
python -m scripts.run_all
```

`run_all.py` chains every stage via `python -m scripts.run_*` subprocess calls.
It checks for cached parquet before deciding whether to re-fetch from ENTSO-E,
and prints labelled `Module: <Name>` progress markers. A cold run downloads the
full history in 30-day API chunks (to stay under ENTSO-E's 100-TimeSeries
response cap) and may take several minutes; subsequent runs reuse the cache.

### Stage by stage

Each stage is independently runnable and reads the previous stage's cached
output:

```bash
python -m scripts.run_ingest      # Stage 1: fetch + clean → fr_da_clean.parquet
python -m scripts.run_features    # Stage 2: features    → dataset.parquet
python -m scripts.run_modelling   # Stage 3: walk-forward → metrics.json, metrics_by_year.csv
python -m scripts.run_curve       # Stage 4: blocks       → curve_signal.csv, curve_blocks.csv
python -m scripts.run_commentary  # Stage 5: LLM          → commentary.{jsonl,md}
```

There is no argparse; behaviour is controlled entirely by the constants in
`config.py` (date windows, peak hours, file paths, timezone).

---

## Outputs

| File | Description |
|------|-------------|
| `fr_da_clean.parquet` | UTC `DatetimeIndex` of DA prices + load/wind/solar forecasts, cleaned |
| `dataset.parquet` | Engineered, leakage-safe feature matrix |
| `metrics.json` | Pooled out-of-sample MAE/RMSE and skill vs baseline |
| `metrics_by_year.csv` | Per-year MAE/RMSE, RMSE/MAE ratio, normalised error |
| `curve_signal.csv` | Per block (base/peak) fair value, bias, dislocation, and directional view |
| `curve_blocks.csv` | Hour accounting / block membership for `n_hours` validation |
| `commentary.md` | Rendered daily driver commentary (numbers grounded in metrics only) |
| `commentary.jsonl` | Full LLM prompt/output/validation log |

---

## Key conventions & guarantees

- **Timezone / DST:** all indexing is UTC-native. Delivery-period boundaries
  (EEX peak = Mon–Fri 08:00–20:00 Europe/Paris) are derived via UTC conversion,
  so spring/autumn transitions are handled correctly. Boundary partial-days are
  excluded from day-length validity checks.
- **Leakage discipline:** every price-derived feature is lagged ≥24h
  (`MIN_PRICE_LAG_HOURS = 24`), reflecting the ~noon CET D-1 auction clear.
  Contemporaneous load/wind/solar *forecasts* are leakage-safe (published
  pre-auction) and used as-is.
- **Validation:** expanding-window walk-forward, refit monthly, no future data in
  any training fold.
- **Negative prices** are retained as legitimate signal, not filtered.
- **Secrets** live only in `.env` / environment variables and are never logged.

---

## Reproducibility notes

- Year-by-year checkpoints encode the data window in their filenames, so a partial
  cache auto-invalidates when the end date advances.
- The training window starts 2016-01-01; `wind_offshore_fc_mw` is dropped entirely
  (structurally absent 2015–2022). The locked OOS window is
  2026-04-01 → 2026-05-31 20:00 (Paris local).
- Stage 5 grounding/QA logic ships with smoke tests that require no API calls.