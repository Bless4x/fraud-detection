"""Run the full pipeline, then score a few test transactions.

    python scripts/run_all.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fraud import score, train  # noqa: E402

if __name__ == "__main__":
    train.main()
    print()
    score.main([])
