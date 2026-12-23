"""Every setting the project uses, in one place.

If you want to change a business assumption (for example how much a wrongly
blocked customer costs the bank), change it here and re-run
``python -m fraud.train``. Nothing else needs to be edited.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# --- Where the data lives ---------------------------------------------------
# Order of preference:
#   1. the FRAUD_DATA environment variable, if set
#   2. data/raw/creditcard.csv inside this project (what scripts/download_data.py writes)
#   3. a shared copy one level up (../data/creditcardfraud/creditcard.csv)
DATA_FILENAME = "creditcard.csv"
RAW_DIR = PROJECT_ROOT / "data" / "raw"
SHARED_DATA = PROJECT_ROOT.parent / "data" / "creditcardfraud" / DATA_FILENAME

REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
MODELS_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODELS_DIR / "fraud_logreg.json"
METRICS_PATH = REPORTS_DIR / "metrics.json"
REPORT_PATH = REPORTS_DIR / "REPORT.md"

# --- Reproducibility --------------------------------------------------------
SEED = 42

# --- Time-based split -------------------------------------------------------
# The oldest 60% of transactions train the model, the next 20% are used to make
# choices (class weight, threshold), and the newest 20% are the final exam.
TRAIN_FRACTION = 0.60
VALIDATION_FRACTION = 0.20  # the remaining 0.20 is the test set

# --- Class weights tried on the validation set ------------------------------
# A number w means "one fraud counts as much as w genuine transactions while
# training". "balanced" lets scikit-learn set w = (#genuine / #fraud) on the
# training data, which is roughly 500 here.
CANDIDATE_FRAUD_WEIGHTS: list = [1, 2, 5, 10, 25, 50, 100, "balanced"]


@dataclass(frozen=True)
class CostModel:
    """What each kind of decision costs the bank, in euros.

    The dataset's ``Amount`` column is in euros (the transactions are from
    European cardholders in September 2013), so all costs are in euros too.

    * Missed fraud (false negative): we lose the transaction amount.
    * False alarm (false positive): we blocked a good customer. The cost covers
      the support call, the embarrassment at the till and the chance the
      customer stops using the card. Nobody knows this number exactly, which
      is why we test several values.
    * Caught fraud (true positive): an analyst spends a few minutes confirming
      it and calling the customer.
    * Correctly approved genuine transaction (true negative): costs nothing.
    """

    false_positive_cost: float = 10.0
    true_positive_cost: float = 2.0


COSTS = CostModel()

# False-alarm costs used for the sensitivity analysis.
FALSE_POSITIVE_COST_GRID: list[float] = [2.0, 5.0, 10.0, 25.0, 50.0]

# Feature columns produced by fraud.data.build_features
V_COLUMNS = [f"V{i}" for i in range(1, 29)]
FEATURES = V_COLUMNS + ["log_amount", "hour_sin", "hour_cos"]


def find_data_file() -> Path:
    """Return the first data file that exists, or explain how to get one."""
    env = os.environ.get("FRAUD_DATA")
    candidates = [Path(env)] if env else []
    candidates += [RAW_DIR / DATA_FILENAME, SHARED_DATA]
    for path in candidates:
        if path.is_file():
            return path
    tried = "\n  ".join(str(p) for p in candidates)
    raise FileNotFoundError(
        "Could not find creditcard.csv. Tried:\n  "
        + tried
        + "\nRun `python scripts/download_data.py` or set FRAUD_DATA to the file's path."
    )
