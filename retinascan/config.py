"""Project-wide constants and default paths.

Everything that must be identical between training (Phase A), the pretrained
comparison (Phase B) and the web app lives here.
"""
from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
CACHE_DIR = DATA_DIR / "cache"
SPLITS_CSV = DATA_DIR / "splits.csv"
DATA_REPORT_JSON = DATA_DIR / "data_report.json"
RUNS_DIR = PROJECT_ROOT / "runs"
MODELS_DIR = PROJECT_ROOT / "models"

KAGGLE_DATASET = "paultimothymooney/kermany2018"

# Class order is fixed forever: it defines the output index of every model.
CLASSES = ["CNV", "DME", "DRUSEN", "NORMAL"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}

DISPLAY_NAMES = {
    "CNV": "Choroidal neovascularisation (wet AMD)",
    "DME": "Diabetic macular edema",
    "DRUSEN": "Drusen (early AMD)",
    "NORMAL": "Normal retina",
}

# urgent referral / routine referral / no referral
URGENCY_OF_CLASS = {
    "CNV": "urgent",
    "DME": "urgent",
    "DRUSEN": "routine",
    "NORMAL": "none",
}
URGENT_CLASSES = [c for c, u in URGENCY_OF_CLASS.items() if u == "urgent"]

STORE_SIZE = 192  # every scan is stored as 192x192 uint8 grayscale
SEED = 42

DISCLAIMER = (
    "RetinaScan is a research and education project, not a medical device. "
    "It must not be used to diagnose or treat anyone."
)
