"""Paths, seeds and fixed settings. Every other module reads paths from here."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]          # project folder (holds logpulse/, docs/, artifacts/)
load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.environ.get("LOGPULSE_DATA") or r"D:\bosch\data")
RAW_DIR = DATA_DIR / "raw"                # extracted raw logs, one folder per dataset
PROCESSED_DIR = DATA_DIR / "processed"    # parquet outputs (pipeline is the only writer)
SAMPLES_DIR = DATA_DIR / "samples"        # LogHub 2k samples + ground-truth templates
ARTIFACTS_DIR = ROOT / "artifacts"        # system bundle per dataset
RUNS_DIR = ROOT / "runs"                  # agent traces
ARCHIVE_DIRS = [RAW_DIR, ROOT]            # where download.py looks for archives before downloading

SEED = 42
CHUNK_LINES = 200_000          # lines per streamed chunk
TIMING_LINES = 500_000         # time this many lines, then print a projection
BUDGET_MINUTES = 20            # projection above this -> slice and log it in profile.json
WINDOWS_MAX_LINES = 2_000_000  # Windows: stream the archive and stop here
SPLIT = (0.6, 0.2, 0.2)        # chronological train / val / test
DRAIN_PERIODIC_RELEARN = False # C2 experiment flag (default OFF): periodic Drain3 re-learning on recent data
UNLABELLED_CALIBRATION = "val" # C3 calibration mode: "val" | "train" | "cv_train_val"
UNLABELLED_PERCENTILE = 0.99   # C3 configurable percentile for unlabelled threshold calibration
ASSUMED_YEAR = {"openssh": 2017, "proxifier": 2016}   # these logs have no year in the timestamp

DATASETS = ["hdfs", "bgl", "windows", "healthapp", "openssh", "proxifier"]
LABELLED = {"hdfs", "bgl"}


def processed(dataset: str) -> Path:
    return PROCESSED_DIR / dataset


def artifacts(dataset: str) -> Path:
    return ARTIFACTS_DIR / dataset


def raw(dataset: str) -> Path:
    return RAW_DIR / dataset


def check_dataset(dataset: str) -> str:
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; choose from {DATASETS}")
    return dataset
