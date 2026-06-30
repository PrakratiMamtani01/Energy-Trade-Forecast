import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

BASELINE_FEATURE = "price_lag_168h"   # last-week same-hour; already in the feature matrix


def default_model_factory():
    return HistGradientBoostingRegressor(
        max_iter=400, learning_rate=0.05, max_leaf_nodes=63,
        l2_regularization=1.0, early_stopping=True, random_state=0,
    )


def metrics(y_true: np.ndarray, y_pred: np.ndarray, tail_q: float = 0.05) -> dict:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    lo, hi = np.quantile(y_true, tail_q), np.quantile(y_true, 1 - tail_q)
    tail = (y_true <= lo) | (y_true >= hi)
    tail_mae = mean_absolute_error(y_true[tail], y_pred[tail]) if tail.any() else np.nan
    return {"mae": round(mae, 3), "rmse": round(rmse, 3),
            "tail_mae": round(tail_mae, 3), "n": int(len(y_true))}


def walk_forward_validate(
    X: pd.DataFrame,
    y: pd.Series,
    initial_train_days: int = 365,
    model_factory=None,
    tail_q: float = 0.05,
) -> tuple[dict, pd.DataFrame]:
    model_factory = model_factory or default_model_factory
    if BASELINE_FEATURE not in X.columns:
        raise KeyError(f"{BASELINE_FEATURE} missing — baseline needs it")
    idx = X.index
    first_test = idx.min() + pd.Timedelta(days=initial_train_days)
    test_months = pd.period_range(first_test, idx.max(), freq="M")

    chunks, n_folds = [], 0
    for p in test_months:
        m_start = p.start_time.tz_localize(idx.tz)
        m_end = (p + 1).start_time.tz_localize(idx.tz)
        tr = idx < m_start
        te = (idx >= m_start) & (idx < m_end)
        if te.sum() == 0 or tr.sum() < initial_train_days * 12:
            continue
        model = model_factory()
        model.fit(X[tr], y[tr])
        chunks.append(pd.DataFrame({
            "y_true": y[te].to_numpy(),
            "y_pred": model.predict(X[te]),
            "y_baseline": X[BASELINE_FEATURE][te].to_numpy(),
        }, index=idx[te]))
        n_folds += 1

    if not chunks:
        raise RuntimeError("no walk-forward folds produced — check initial_train_days vs span")
    oos = pd.concat(chunks).sort_index()
    summary = {
        "baseline": metrics(oos["y_true"].to_numpy(), oos["y_baseline"].to_numpy(), tail_q),
        "model": metrics(oos["y_true"].to_numpy(), oos["y_pred"].to_numpy(), tail_q),
        "n_folds": n_folds,
    }
    return summary, oos

def per_year_metrics(oos: pd.DataFrame, tail_q: float = 0.05) -> pd.DataFrame:
    """
    oos : time-indexed frame with columns y_true, y_pred, y_baseline.
    Returns one row per year (plus an 'ALL' row), wide over model/baseline.
    """
    rows = []
    groups = [(str(yr), df) for yr, df in oos.groupby(oos.index.year)]
    groups.append(("ALL", oos))
 
    for label, g in groups:
        yt = g["y_true"].to_numpy()
        mean_p = yt.mean()
        rec = {"year": label, "n": len(g), "mean_price": round(mean_p, 2)}
        for who, col in [("model", "y_pred"), ("base", "y_baseline")]:
            m = metrics(yt, g[col].to_numpy(), tail_q)
            rec[f"{who}_mae"] = m["mae"]
            rec[f"{who}_rmse"] = m["rmse"]
            rec[f"{who}_tail_mae"] = m["tail_mae"]
            rec[f"{who}_rmse_mae"] = round(m["rmse"] / m["mae"], 2) if m["mae"] else np.nan
            rec[f"{who}_nmae"] = round(m["mae"] / mean_p, 3) if mean_p else np.nan
        rec["mae_skill_%"] = round(100 * (1 - rec["model_mae"] / rec["base_mae"]), 1)
        rows.append(rec)
 
    return pd.DataFrame(rows).set_index("year")