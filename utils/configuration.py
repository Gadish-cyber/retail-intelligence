from __future__ import annotations

import logging
import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
DEFAULT_DATASET = DATA_RAW / "Online Retail.xlsx"
EXTERNAL_DATASET = Path(r"C:\Users\Student\Music\online+retail\Online Retail.xlsx")
RANDOM_STATE = 42


def configure_logging() -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    logging.basicConfig(
        level=os.getenv("RETAIL_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )