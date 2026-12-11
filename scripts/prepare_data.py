"""Build the 192x192 cache and the patient-level split (same as notebook section 1).

    python scripts/prepare_data.py --download
    python scripts/prepare_data.py --data-dir "D:/datasets/kermany2018"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from retinascan import config as C  # noqa: E402
from retinascan import data as D  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--download", action="store_true", help="download with kagglehub (needs Kaggle credentials)")
    src.add_argument("--data-dir", type=Path, help="folder containing OCT2017/ (or OCT2017/ itself)")
    ap.add_argument("--crop-borders", action="store_true", help="crop uniform white/black padding before resizing")
    ap.add_argument("--phash-distance", type=int, default=0, help="max phash bit difference counted as duplicate")
    ap.add_argument("--keep-all-copies", action="store_true", help="keep every copy of same-label duplicates")
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    root = D.download_kermany() if args.download else args.data_dir
    split, report = D.prepare_dataset(
        root, C.CACHE_DIR, C.SPLITS_CSV, C.DATA_REPORT_JSON,
        crop_borders=args.crop_borders, phash_max_distance=args.phash_distance,
        keep_one_copy=not args.keep_all_copies, seed=args.seed, workers=args.workers,
    )
    print("\nPer class:\n", D.class_patient_summary(split))
    print("\nPer split:\n", D.split_summary(split).to_string())
    print("\nDuplicates:", report["duplicates"])
    print("Original test/train patient overlap:", report["original_split_overlap"])
    print(f"\nReport: {C.DATA_REPORT_JSON}")


if __name__ == "__main__":
    main()
