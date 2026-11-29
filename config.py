"""Project-wide configuration.

All paths are resolved relative to this file so the project can be run
from any working directory with ``python run_all.py``.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
MODEL_DIR = RESULTS_DIR / "models"

# UCI Machine Learning Repository: Online Shoppers Purchasing Intention (id=468)
DATA_URL = (
    "https://archive.ics.uci.edu/static/public/468/"
    "online+shoppers+purchasing+intention+dataset.zip"
)
RAW_CSV = RAW_DIR / "online_shoppers_intention.csv"

TARGET = "Revenue"

NUMERIC_FEATURES = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "PageValues",
    "SpecialDay",
]

CATEGORICAL_FEATURES = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
]

# Reproducibility
SEED = 42

# 64% train / 16% validation / 20% test (stratified)
TEST_SIZE = 0.20
VAL_RATIO = 0.20

# 5-fold CV on the 80% training pool (main model stability check)
N_FOLDS = 5

# MindSpore MLP hyper-parameters
HIDDEN_DIMS = (64, 32)
DROPOUT = 0.2
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 64
MAX_EPOCHS = 100
PATIENCE = 12
