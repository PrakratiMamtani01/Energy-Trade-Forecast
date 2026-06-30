"""Stage 2 entry point - clean + QA report.

Logic lives in data_cleaning.py; paths come from config.py.
"""
from config import QA_DIR, CLEAN_PARQUET
from data_cleaning import run_pipeline, _print_summary, _print_clean_summary

if __name__ == "__main__":
    report, clean_report, _ = run_pipeline()
    _print_summary(report)
    _print_clean_summary(clean_report)
    print(f"\nwrote: {QA_DIR}/qa_report.json, clean_report.json, qa_coverage.csv, "
          f"figs | {CLEAN_PARQUET}")