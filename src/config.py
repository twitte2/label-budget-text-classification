"""Project-wide settings. Everything that defines the experiment lives here so
that every arm uses exactly the same data, sizes and seeds."""
import os
from pathlib import Path

# Root of the shared NRP volume (mounted at /data in every job).
ROOT = Path(os.environ.get("CS7050_ROOT", "/data"))
RAW_DIR = ROOT / "raw"
PROC_DIR = ROOT / "processed"
RESULTS_DIR = ROOT / "results"
PRED_DIR = RESULTS_DIR / "preds"
ANALYSIS_DIR = RESULTS_DIR / "analysis"

# File format for processed data. Parquet on NRP; tests may switch to pickle.
DF_FORMAT = os.environ.get("CS7050_FORMAT", "parquet")
DATASET_FILE = PROC_DIR / f"dataset.{DF_FORMAT}"

CFPB_URL = "https://files.consumerfinance.gov/ccdb/complaints.csv.zip"
DATE_START = "2023-01-01"
DATE_END = "2024-12-31"

# ---- Experiment design (from the proposal) ----
N_CLASSES = 9                      # Product, 9 categories
TOTAL_SAMPLE = 70_000              # ~70k complaints total
TEST_SIZE = 20_000                 # frozen stratified test set
TRAIN_SIZES = [100, 500, 2_000, 10_000, 50_000]   # nested training sets
SEEDS = [0, 1, 2]                  # three seeds per point
DATA_SEED = 7050                   # fixes the sample and the test set
MIN_PER_CLASS = 2                  # class-imbalance floor for the smallest sets
LLM_TEST_SIZE = 2_000              # stratified slice of the test set for the LLM arms
                                   # (course GPU is a GTX 1080 Ti); every method is
                                   # compared on this same slice in the analysis
CANDIDATE_SIZE = 150_000           # pool sampled before near-duplicate removal
NEAR_DUP_THRESHOLD = 0.8           # MinHash Jaccard threshold


def ensure_dirs():
    for d in (RAW_DIR, PROC_DIR, RESULTS_DIR, PRED_DIR, ANALYSIS_DIR):
        d.mkdir(parents=True, exist_ok=True)
