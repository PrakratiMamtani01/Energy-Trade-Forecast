#!/usr/bin/env python3
"""run_all.py - run the FR power pipeline end to end, in order."""

import subprocess
import sys
from pathlib import Path

from config import DATASET_PARQUET

ROOT = Path(__file__).resolve().parent.parent

# data_fetch writes this file; data_cleaning reads it.
# Missing -> fetch first; present -> go straight into the pipeline.
DATA_PATH = ROOT / DATASET_PARQUET


def run(label, module):
    print(f"\nModule: {label}")
    if subprocess.run([sys.executable, "-m", module], cwd=ROOT).returncode != 0:
        sys.exit(f"{label} failed.")


if not DATA_PATH.exists():
    run("Data Fetch", "scripts.run_fetch")

run("Data QA", "scripts.run_cleaning")
run("Modelling", "scripts.run_modelling")
run("Curve", "scripts.run_curve")
run("Commentary", "scripts.run_commentary")

print("\nDone.")