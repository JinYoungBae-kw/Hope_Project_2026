"""Build wearable-only training features with HR stress-proxy additions.

This keeps the original wearable-only merge logic, but uses hr_features_plus.csv
as the HR table. No questionnaire or baseline static features are added.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from features import build_training_features


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HR = PROJECT_ROOT / "data" / "features" / "hr_features_plus.csv"
DEFAULT_STEP = PROJECT_ROOT / "data" / "features" / "step_features.csv"
DEFAULT_SLEEP = PROJECT_ROOT / "data" / "features" / "sleep_features.csv"
DEFAULT_PANIC = PROJECT_ROOT / "data" / "preprocessed" / "panic_preprocessed.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "train" / "features_plus_hr.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge wearable features and HR stress-proxy additions for training."
    )
    parser.add_argument("--hr", type=Path, default=DEFAULT_HR)
    parser.add_argument("--step", type=Path, default=DEFAULT_STEP)
    parser.add_argument("--sleep", type=Path, default=DEFAULT_SLEEP)
    parser.add_argument("--panic", type=Path, default=DEFAULT_PANIC)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    features = build_training_features(
        args.hr,
        args.step,
        args.sleep,
        args.panic,
        args.output,
    )

    print(f"Saved: {args.output}")
    print(f"Rows: {len(features):,}")
    print(f"IDs: {features['ID'].nunique():,}")
    print(f"Columns: {len(features.columns):,}")
    print("Label counts:")
    print(features["panic"].value_counts(dropna=False).sort_index().to_string())


if __name__ == "__main__":
    main()
