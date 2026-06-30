import os
import time
import logging
from datetime import datetime, timedelta, timezone
from xml.etree import ElementTree as ET
from dotenv import load_dotenv
load_dotenv()

import requests
import pandas as pd

logger = logging.getLogger(__name__)

BASE_URL = "https://web-api.tp.entsoe.eu/api"
FR_EIC = "10YFR-RTE------C"

# ISO-8601 duration -> minutes. Only the resolutions ENTSO-E actually emits.
_RESOLUTION_MINUTES = {
    "PT15M": 15,
    "PT30M": 30,
    "PT60M": 60,
    "P1D": 60 * 24,
    "P7D": 60 * 24 * 7,
}

# psrType -> tidy column name (14.1.D). FR is overwhelmingly onshore + solar.
_PSR_COLUMN = {
    "B16": "solar_fc_mw",
    "B18": "wind_offshore_fc_mw",
    "B19": "wind_onshore_fc_mw",
}


# --------------------------------------------------------------------------- #
# low-level request
# --------------------------------------------------------------------------- #
def _get_token() -> str:
    token = os.getenv("ENTSOE_API_TOKEN")
    if not token:
        raise RuntimeError(
            "ENTSOE_API_TOKEN not set. Export your Transparency Platform token:\n"
            "  export ENTSOE_API_TOKEN='xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx'"
        )
    return token


def _request(params: dict, max_retries: int = 3, pause: float = 1.0) -> str:
    """Single GET -> XML text. Retries on 5xx / connection errors.

    The token is injected here and stripped from any log line, so it never
    lands in stdout or a log file.
    """
    params = {**params, "securityToken": _get_token()}
    safe = {k: v for k, v in params.items() if k != "securityToken"}

    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(BASE_URL, params=params, timeout=60)
        except requests.RequestException as exc:
            logger.warning("network error %d/%d: %s", attempt, max_retries, exc)
            time.sleep(pause * attempt)
            continue

        if resp.status_code == 200:
            return resp.text
        if resp.status_code == 401:
            raise RuntimeError("401 Unauthorized -- check ENTSOE_API_TOKEN.")
        if resp.status_code == 400:
            # 400 usually means "no matching data in this window". ENTSO-E
            # returns an Acknowledgement doc with a reason; the parser will
            # find no TimeSeries and yield an empty frame.
            logger.info("400 (likely no data) for %s", safe)
            return resp.text
        logger.warning("HTTP %d %d/%d for %s",
                       resp.status_code, attempt, max_retries, safe)
        time.sleep(pause * attempt)

    raise RuntimeError(f"failed after {max_retries} retries: {safe}")


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #
def _to_utc(text: str) -> pd.Timestamp:
    ts = pd.Timestamp(text)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _resolution_minutes(res_text: str) -> int:
    if res_text not in _RESOLUTION_MINUTES:
        raise ValueError(f"unsupported resolution {res_text!r}")
    return _RESOLUTION_MINUTES[res_text]


def _parse_xml(xml_text: str) -> pd.DataFrame:
    """ENTSO-E TimeSeries XML -> long DataFrame [timestamp, value, psr_type].

    Works for A44 (price.amount) and A65/A69 (quantity). Namespace-agnostic.
    """
    root = ET.fromstring(xml_text)
    rows = []

    for ts in root.findall(".//{*}TimeSeries"):
        psr_node = ts.find(".//{*}MktPSRType/{*}psrType")
        psr_type = psr_node.text if psr_node is not None else None

        for period in ts.findall(".//{*}Period"):
            start = _to_utc(period.findtext(".//{*}timeInterval/{*}start"))
            step = pd.Timedelta(minutes=_resolution_minutes(
                period.findtext("{*}resolution")))

            pos_val: dict[int, float] = {}
            for point in period.findall("{*}Point"):
                pos = int(point.findtext("{*}position"))
                raw = point.findtext("{*}price.amount")  # A44
                if raw is None:
                    raw = point.findtext("{*}quantity")   # A65 / A69
                pos_val[pos] = float(raw)

            if not pos_val:
                continue

            # Fill every position 1..max; forward-fill handles A03 encoding
            # where only changed points are listed.
            last = None
            for pos in range(1, max(pos_val) + 1):
                if pos in pos_val:
                    last = pos_val[pos]
                rows.append({
                    "timestamp": start + (pos - 1) * step,
                    "value": last,
                    "psr_type": psr_type,
                })

    if not rows:
        return pd.DataFrame(columns=["timestamp", "value", "psr_type"])
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# windowed fetch
# --------------------------------------------------------------------------- #
def _date_windows(start: datetime, end: datetime, days: int):
    cur = start
    while cur < end:
        nxt = min(cur + timedelta(days=days), end)
        yield cur, nxt
        cur = nxt


def _fmt(dt: datetime) -> str:
    """ENTSO-E period param: yyyyMMddHHmm in UTC."""
    return dt.astimezone(timezone.utc).strftime("%Y%m%d%H%M")


def _fetch_long(base_params: dict, start: datetime, end: datetime,
                chunk_days: int = 30, polite_pause: float = 0.25) -> pd.DataFrame:
    frames = []
    for w_start, w_end in _date_windows(start, end, chunk_days):
        params = {**base_params,
                  "periodStart": _fmt(w_start),
                  "periodEnd": _fmt(w_end)}
        logger.info("fetch %s %s..%s",
                    base_params.get("documentType"), _fmt(w_start), _fmt(w_end))
        df = _parse_xml(_request(params))
        if not df.empty:
            frames.append(df)
        time.sleep(polite_pause)

    if not frames:
        return pd.DataFrame(columns=["timestamp", "value", "psr_type"])
    return pd.concat(frames, ignore_index=True)


# --------------------------------------------------------------------------- #
# public API -- one function per endpoint
# --------------------------------------------------------------------------- #
def fetch_day_ahead_prices(start, end, eic: str = FR_EIC,
                           chunk_days: int = 30) -> pd.DataFrame:
    #12.1.D: hourly DA price. Indexed by UTC timestamp.
    params = {
        "documentType": "A44",
        "contract_MarketAgreement.type": "A01",  # day-ahead
        "in_Domain": eic,
        "out_Domain": eic,                        # must equal in_Domain for prices
    }
    long = _fetch_long(params, start, end, chunk_days)
    return (long[["timestamp", "value"]]
            .rename(columns={"value": "da_price_eur_mwh"})
            .drop_duplicates("timestamp")
            .set_index("timestamp")
            .sort_index())


def fetch_load_forecast(start, end, eic: str = FR_EIC,
                        chunk_days: int = 30) -> pd.DataFrame:
    """6.1.B day-ahead total load forecast (leakage-safe)."""
    params = {
        "documentType": "A65",
        "processType": "A01",                     # day-ahead
        "outBiddingZone_Domain": eic,
    }
    long = _fetch_long(params, start, end, chunk_days)
    return (long[["timestamp", "value"]]
            .rename(columns={"value": "load_fc_mw"})
            .drop_duplicates("timestamp")
            .set_index("timestamp")
            .sort_index())


def fetch_wind_solar_forecast(start, end, eic: str = FR_EIC,
                              chunk_days: int = 30) -> pd.DataFrame:
    """14.1.D -> day-ahead wind/solar forecast, one column per psrType."""
    params = {
        "documentType": "A69",
        "processType": "A01",                     # day-ahead
        "in_Domain": eic,
    }
    long = _fetch_long(params, start, end, chunk_days)
    if long.empty:
        return pd.DataFrame()
    long["column"] = long["psr_type"].map(_PSR_COLUMN).fillna(long["psr_type"])
    wide = (long.pivot_table(index="timestamp", columns="column",
                             values="value", aggfunc="mean")
            .sort_index())
    wide.columns.name = None
    return wide


# --------------------------------------------------------------------------- #
# alignment -- the canonical-index merge (fixes the price overhang)
# --------------------------------------------------------------------------- #
def canonical_index(start: datetime, end: datetime) -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="h", tz="UTC", inclusive="left")


def build_dataset(start: datetime, end: datetime, eic: str = FR_EIC,
                  chunk_days: int = 30) -> pd.DataFrame:

    idx = canonical_index(start, end)
    prices = fetch_day_ahead_prices(start, end, eic, chunk_days).reindex(idx)
    load = fetch_load_forecast(start, end, eic, chunk_days).reindex(idx)
    res = fetch_wind_solar_forecast(start, end, eic, chunk_days)
    res = res.reindex(idx) if not res.empty else pd.DataFrame(index=idx)

    df = prices.join(load, how="left").join(res, how="left")
    df.index.name = "timestamp_utc"
    return df


def coverage_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Per-column missingness on the canonical grid -> small QA table."""
    total = len(df)
    rows = [{
        "column": c,
        "missing": int(df[c].isna().sum()),
        "missing_pct": round(df[c].isna().mean() * 100, 3),
    } for c in df.columns]
    summary = pd.DataFrame(rows)
    summary.attrs["rows"] = total
    return summary


# --------------------------------------------------------------------------- #
# smoke test (single window, aligned)
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    end = datetime(2026, 1, 8, tzinfo=timezone.utc)   # one-week smoke test

    df = build_dataset(start, end)
    print(f"\n=== aligned dataset: {df.shape} ===")
    print(df.head())
    print("\n=== coverage ===")
    print(coverage_summary(df).to_string(index=False))
    df.to_csv("fr_dataset_sample.csv")