import os

# --- columns -------------------------------------------------------------- #
TARGET_COL = "da_price_eur_mwh"
DRIVER_COLS = ["load_fc_mw", "solar_fc_mw", "wind_onshore_fc_mw"]

# --- time / calendar ------------------------------------------------------ #
LOCAL_TZ = "Europe/Paris"
PEAK_START_H = 8                 # EEX/EPEX peak block: 08:00-20:00 local, right-open
PEAK_END_H = 20                  # i.e. hours 8..19 inclusive
PEAK_HOURS_LOCAL = range(PEAK_START_H, PEAK_END_H)

# --- leakage / features --------------------------------------------------- #
MIN_PRICE_LAG_HOURS = 24
PRICE_LAGS_H = [24, 48, 168]

# --- evaluation window ---------------------------------------------------- #
OOS_START = "2026-04-01"
OOS_END = "2026-05-31 20:00"

# --- paths (single source of truth) --------------------------------------- #
DATA_DIR = "data/fr"
DATASET_PARQUET  = os.path.join(DATA_DIR, "fr_da_dataset.parquet")  # fetch out / clean in
CLEAN_PARQUET    = os.path.join(DATA_DIR, "fr_da_clean.parquet")    # clean out / model+curve+commentary in
QA_DIR           = os.path.join(DATA_DIR, "qa")
COVERAGE_CSV     = os.path.join(DATA_DIR, "fr_coverage.csv")
CURVE_BLOCKS_CSV = os.path.join(DATA_DIR, "curve_blocks.csv")
CURVE_SIGNAL_CSV = os.path.join(DATA_DIR, "curve_signal.csv")

# --- model evaluation metrics ---------------------------------------------------- #
METRICS_JSON = os.path.join(DATA_DIR, "metrics.json")
METRICS_BY_YEAR_CSV = os.path.join(DATA_DIR, "metrics_by_year.csv")