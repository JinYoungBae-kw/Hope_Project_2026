"""Build training features with wearable and baseline questionnaire features.

This extends the wearable-only merge with ID-level static features:
CTQ_2, CTQ_4, CTQ_5, STAI_X2, BRIAN, and age.

Merge logic follows the original study style:
1. Use daily HR features as the base table.
2. Left-merge step, sleep, and panic labels by ID/date.
3. Left-merge questionnaire/baseline features by ID.
4. Drop days without HR acrophase.
5. Fill remaining missing values with 0.
6. Remove panic-day rows where panic == 2.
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
DEFAULT_CTQ = PROJECT_ROOT / "data" / "preprocessed" / "ctq_preprocessed.csv"
DEFAULT_STAI = PROJECT_ROOT / "data" / "preprocessed" / "stai_preprocessed.csv"
DEFAULT_BRIAN = PROJECT_ROOT / "data" / "preprocessed" / "brian_preprocessed.csv"
DEFAULT_AGE = PROJECT_ROOT / "data" / "preprocessed" / "age_preprocessed.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "train" / "features_plus.csv"


STATIC_FEATURE_COLUMNS = ["CTQ_2", "CTQ_4", "CTQ_5", "STAI_X2", "BRIAN", "age"]


def read_daily_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"ID": "string", "date": "string"})
    required = {"ID", "date"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    df = df.dropna(subset=["ID", "date"])
    df = df.drop_duplicates(subset=["ID", "date"], keep="first", ignore_index=True)
    return df


def read_static_csv(path: Path, expected_columns: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"ID": "string"})
    required = {"ID", *expected_columns}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")

    df = df.loc[:, ["ID", *expected_columns]].copy()
    df = df.dropna(subset=["ID"])
    df = df.drop_duplicates(subset=["ID"], keep="first", ignore_index=True)
    for column in expected_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def build_training_features_plus(
    hr_path: Path,
    step_path: Path,
    sleep_path: Path,
    panic_path: Path,
    ctq_path: Path,
    stai_path: Path,
    brian_path: Path,
    age_path: Path,
    output_path: Path,
) -> pd.DataFrame:
    hr = read_daily_csv(hr_path)
    step = read_daily_csv(step_path)
    sleep = read_daily_csv(sleep_path)
    panic = read_daily_csv(panic_path)

    daily_list = [hr, step, sleep, panic]
    merged = reduce(
        lambda left, right: pd.merge(left, right, on=["ID", "date"], how="left"),
        daily_list,
    )

    ctq = read_static_csv(ctq_path, ["CTQ_2", "CTQ_4", "CTQ_5"])
    stai = read_static_csv(stai_path, ["STAI_X2"])
    brian = read_static_csv(brian_path, ["BRIAN"])
    age = read_static_csv(age_path, ["age"])

    for static_features in [ctq, stai, brian, age]:
        merged = pd.merge(merged, static_features, on="ID", how="left")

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
        description="Merge wearable features, baseline questionnaire features, and panic labels."
    )
    parser.add_argument("--hr", type=Path, default=DEFAULT_HR)
    parser.add_argument("--step", type=Path, default=DEFAULT_STEP)
    parser.add_argument("--sleep", type=Path, default=DEFAULT_SLEEP)
    parser.add_argument("--panic", type=Path, default=DEFAULT_PANIC)
    parser.add_argument("--ctq", type=Path, default=DEFAULT_CTQ)
    parser.add_argument("--stai", type=Path, default=DEFAULT_STAI)
    parser.add_argument("--brian", type=Path, default=DEFAULT_BRIAN)
    parser.add_argument("--age", type=Path, default=DEFAULT_AGE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    features = build_training_features_plus(
        args.hr,
        args.step,
        args.sleep,
        args.panic,
        args.ctq,
        args.stai,
        args.brian,
        args.age,
        args.output,
    )

    print(f"Saved: {args.output}")
    print(f"Rows: {len(features):,}")
    print(f"IDs: {features['ID'].nunique():,}")
    print(f"Columns: {len(features.columns):,}")
    print("Label counts:")
    print(features["panic"].value_counts(dropna=False).sort_index().to_string())
    print("Static feature non-zero ID counts:")
    for column in STATIC_FEATURE_COLUMNS:
        nonzero_ids = features.loc[features[column] != 0, "ID"].nunique()
        print(f"{column}: {nonzero_ids}")


if __name__ == "__main__":
    main()






