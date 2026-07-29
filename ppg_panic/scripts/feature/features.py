"""Build the final wearable-only training feature table.

This follows the original study merge logic with only the wearable sources:
1. Use daily HR features as the base table.
2. Left-merge step, sleep, and panic labels by ID/date.
3. Drop days without HR acrophase, matching dropna(subset=["acr"]).
4. Fill remaining missing values with 0.
5. Remove panic-day rows where panic == 2.
"""

from __future__ import annotations

import argparse
from functools import reduce
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HR = PROJECT_ROOT / "data" / "features" / "hr_features.csv"
DEFAULT_STEP = PROJECT_ROOT / "data" / "features" / "step_features.csv"
DEFAULT_SLEEP = PROJECT_ROOT / "data" / "features" / "sleep_features.csv"
DEFAULT_PANIC = PROJECT_ROOT / "data" / "preprocessed" / "panic_preprocessed.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "train" / "features.csv"


def read_feature_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"ID": "string", "date": "string"})
    required = {"ID", "date"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["ID", "date"])
    df = df.drop_duplicates(subset=["ID", "date"], keep="first", ignore_index=True)
    return df


def build_training_features(
    hr_path: Path,
    step_path: Path,
    sleep_path: Path,
    panic_path: Path,
    output_path: Path,
) -> pd.DataFrame:
    hr = read_feature_csv(hr_path)
    step = read_feature_csv(step_path)
    sleep = read_feature_csv(sleep_path)
    panic = read_feature_csv(panic_path)

    data_list = [hr, step, sleep, panic]
    merged = reduce(
        lambda left, right: pd.merge(left, right, on=["ID", "date"], how="left"),
        data_list,
    )

    if "HR_acrophase" not in merged.columns:
        raise ValueError("HR_acrophase is required to apply original merge filtering.")

    merged = merged.dropna(subset=["HR_acrophase"], axis=0)
    merged = merged.fillna(0)
    merged = merged.drop_duplicates(subset=["ID", "date"], keep="first")
    merged = merged.loc[merged["panic"] != 2].copy()

    merged["panic"] = pd.to_numeric(merged["panic"], errors="coerce").fillna(0).astype(int)
    merged = merged.sort_values(["ID", "date"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(output_path, index=False, encoding="utf-8-sig")
    return merged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge wearable features and panic labels for training."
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
