import pandas as pd
import json
 
from config import TARGET_COL, DRIVER_COLS, CLEAN_PARQUET, METRICS_JSON, METRICS_BY_YEAR_CSV, OOS_START, OOS_END
from data_features import build_features
from data_modelling import walk_forward_validate, per_year_metrics
 
 
def main():
    df = pd.read_parquet(CLEAN_PARQUET)
 
    X, y, manifest = build_features(df, TARGET_COL, DRIVER_COLS)
    print(manifest)                 # rows in/out, feature names
    print(X.shape, y.shape)         # sanity check
 
    summary, oos = walk_forward_validate(X, y, initial_train_days=365)
 
    
    by_year = per_year_metrics(oos)

    with open(METRICS_JSON, "w") as f:
        json.dump({"oos_window": [OOS_START, OOS_END], **summary}, f, indent=2, default=str)
    by_year.to_csv(METRICS_BY_YEAR_CSV)

    sub = oos[["y_pred"]].copy()
    sub.index.name = "id"           # id = UTC timestamp
    sub.to_csv("submission.csv")

    print(summary)
    print(by_year.to_string())
    print(f"wrote submission.csv ({len(sub)} rows)")
 
 
if __name__ == "__main__":
    main()