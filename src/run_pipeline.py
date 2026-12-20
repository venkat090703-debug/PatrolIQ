"""Run the whole PatrolIQ pipeline end to end.

python -m src.run_pipeline              # all steps (downloads data if missing)
python -m src.run_pipeline --from clustering
"""
from __future__ import annotations

import argparse
import time

from src import (clustering, data_preprocessing, dimensionality_reduction, download_data, eda, export_app_data,
                 feature_engineering)
from src.config import RAW_CSV

STEPS = [
    ("download", lambda: None if RAW_CSV.exists() else download_data.download()),
    ("preprocess", data_preprocessing.main),
    ("features", feature_engineering.main),
    ("eda", eda.main),
    ("clustering", clustering.main),
    ("dimred", dimensionality_reduction.main),
    ("export", export_app_data.main),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="download", choices=[s for s, _ in STEPS])
    start = [s for s, _ in STEPS].index(ap.parse_args().start)
    for name, fn in STEPS[start:]:
        t0 = time.time()
        print(f"\n===== {name} =====")
        fn()
        print(f"===== {name} done in {time.time() - t0:.0f}s =====")


if __name__ == "__main__":
    main()
