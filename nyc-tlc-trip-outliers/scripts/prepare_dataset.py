from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_pipeline import PROCESSED_DATA_PATH, RAW_DATA_PATH, build_analysis_dataset


def main() -> None:
    frame = build_analysis_dataset()
    print(f"Raw file: {RAW_DATA_PATH}")
    print(f"Processed file: {PROCESSED_DATA_PATH}")
    print(f"Rows: {len(frame)}")


if __name__ == "__main__":
    main()
