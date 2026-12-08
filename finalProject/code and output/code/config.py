"""Paths and the fixed settings shared by every script."""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]          # project root (holds midsem/ and endsem/)
ENDSEM = ROOT / "endsem"
CLEAN_PARQUET = ROOT / "midsem" / "Data-Science-2026-Project-main" / "data" / "processed" / "hmda_clean.parquet"
CACHE = ENDSEM / "cache"                            # arrays reused by every later stage
OUTPUTS = ENDSEM / "outputs"                        # sampling_runs.csv, model_comparison.csv
SLIDES = ENDSEM / "slides"
REPORT = ENDSEM / "report"
CACHE.mkdir(parents=True, exist_ok=True)
OUTPUTS.mkdir(parents=True, exist_ok=True)

SEED = 42           # one seed for the split and all sampling
TEST_SIZE = 0.2     # 80/20 split, stratified on the label

SOLVER = "lbfgs"    # handles L2 + sparse + sample weights, leaves the intercept unpenalised
TOL = 1e-8          # tight: later plots show gaps of ~1e-4, a loose solver would add noise of that size
MAX_ITER = 10000
C_GRID = np.logspace(-3, 1, 9)                      # 1e-3 ... 10; tuning extends it at an edge
N_FOLDS = 5
THRESH_GRID = np.arange(0.05, 0.951, 0.01)
N_TIMING_REPEATS = 5
N_TRAIN = 255408    # full training rows; weights are always rescaled to sum to this
