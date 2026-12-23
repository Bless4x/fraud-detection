"""Download the Kaggle credit card fraud dataset into data/raw/.

    python scripts/download_data.py
    python scripts/download_data.py --copy-from path/to/creditcard.csv   # use a file you already have

Kaggle needs you to be logged in. Newer Kaggle accounts give you an API token
(it starts with KGAT_) instead of the old kaggle.json file, and either works:

  1. On kaggle.com go to Settings -> API -> "Generate New Token" and copy the token.
  2. Either save it as a single line in ~/.kaggle/access_token
     (on Windows: C:\\Users\\<you>\\.kaggle\\access_token, no file extension),
     or set it for the current terminal:
         PowerShell:  $env:KAGGLE_API_TOKEN = "KGAT_..."
         bash:        export KAGGLE_API_TOKEN=KGAT_...
  3. Run this script.

The data (about 150 MB unzipped) is never committed to git: data/ is in .gitignore.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

DATASET = "mlg-ulb/creditcardfraud"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
TARGET = RAW_DIR / "creditcard.csv"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--copy-from", type=Path, help="copy an already-downloaded creditcard.csv")
    parser.add_argument("--force", action="store_true", help="download again even if the file exists")
    args = parser.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    if TARGET.exists() and not args.force:
        print(f"Already there: {TARGET}")
        return 0

    if args.copy_from:
        shutil.copyfile(args.copy_from, TARGET)
        print(f"Copied {args.copy_from} -> {TARGET}")
        return 0

    kaggle = shutil.which("kaggle")
    cmd = ([kaggle] if kaggle else [sys.executable, "-m", "kaggle"]) + [
        "datasets", "download", "-d", DATASET, "-p", str(RAW_DIR), "--unzip",
    ]
    print("Running:", " ".join(cmd))
    result = subprocess.run(cmd)
    if result.returncode != 0 or not TARGET.exists():
        print("\nDownload failed. Check that the kaggle package is installed (pip install kaggle)")
        print("and that your token is set up (see the instructions at the top of this file).")
        return 1
    print(f"Saved {TARGET}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
