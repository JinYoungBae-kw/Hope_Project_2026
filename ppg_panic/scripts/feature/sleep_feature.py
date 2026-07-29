"""Extract sleep features from preprocessed wearable sleep data.

The original study used sleep timing features only:
- sleep_duration = Wake_up_time - Bedtime
- sleep_in = Date - Bedtime
- sleep_out = Date - Wake_up_time

This project keeps the same calculations and writes the model-facing names used
after the original merge step.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "preprocessed" / "sleep_preprocessed.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "features" / "sleep_features.csv"

FINAL_COLUMNS = [
    "ID",
    "date",
    "sleep_duration",
    "sleep_onset_time",
    "sleep_out_time",
]


def load_sleep(path: Path) -> pd.DataFrame:
    sleep = pd.read_csv(
        path,
        dtype={
            "ID": "string",
            "date": "string",
            "bedtime": "string",
            "wake_up_time": "string",
        },
    )
    required = {"ID", "date", "bedtime", "wake_up_time"}
    missing = required - set(sleep.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")

    sleep = sleep.loc[:, ["ID", "date", "bedtime", "wake_up_time"]].copy()
    sleep["date"] = pd.to_datetime(sleep["date"], errors="coerce")
    sleep["bedtime"] = pd.to_datetime(sleep["bedtime"], errors="coerce")
    sleep["wake_up_time"] = pd.to_datetime(sleep["wake_up_time"], errors="coerce")
    sleep = sleep.dropna(subset=["ID", "date", "bedtime", "wake_up_time"])
    sleep = sleep.sort_values(["ID", "date", "bedtime"]).reset_index(drop=True)
    return sleep


def build_sleep_features(input_path: Path, output_path: Path) -> pd.DataFrame:
    sleep = load_sleep(input_path)

    features = pd.DataFrame()
    features["ID"] = sleep["ID"]
    features["date"] = sleep["date"].dt.strftime("%Y-%m-%d")
    features["sleep_duration"] = (
        sleep["wake_up_time"] - sleep["bedtime"]
    ).dt.total_seconds() / 3600
    features["sleep_onset_time"] = (
        sleep["date"] - sleep["bedtime"]
    ).dt.total_seconds() / 3600
    features["sleep_out_time"] = (
        sleep["date"] - sleep["wake_up_time"]
    ).dt.total_seconds() / 3600

    features = features.loc[:, FINAL_COLUMNS]
    features = features.drop_duplicates(subset=["ID", "date"], keep="first")
    features = features.sort_values(["ID", "date"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False, encoding="utf-8-sig")
    return features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract original-study sleep timing features."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    features = build_sleep_features(args.input, args.output)
    print(f"Saved: {args.output}")
    print(f"Rows: {len(features):,}")
    print(f"IDs: {features['ID'].nunique():,}")
    print(f"Columns: {len(features.columns):,}")


if __name__ == "__main__":
    main()
