"""Extract step-count features from preprocessed wearable step data.

The original study used four daily step features from non-zero step counts:
- foot variance
- foot maximum
- foot mean
- mean of hourly foot variance

This project writes the model-facing names used after the original merge step.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "preprocessed" / "step_preprocessed.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "features" / "step_features.csv"

FINAL_COLUMNS = [
    "ID",
    "date",
    "steps_variance",
    "steps_maximum",
    "steps_mean",
    "steps_hvar_mean",
]


def load_steps(path: Path) -> pd.DataFrame:
    steps = pd.read_csv(
        path,
        dtype={"ID": "string", "date": "string", "time": "string"},
    )
    required = {"ID", "date", "time", "steps"}
    missing = required - set(steps.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")

    steps = steps.loc[:, ["ID", "date", "time", "steps"]].copy()
    steps["steps"] = pd.to_numeric(steps["steps"], errors="coerce").fillna(0)
    steps["date"] = pd.to_datetime(steps["date"], errors="coerce").dt.strftime(
        "%Y-%m-%d"
    )
    steps = steps.dropna(subset=["ID", "date", "time"])
    steps = steps.sort_values(["ID", "date", "time"]).reset_index(drop=True)
    return steps


def build_step_features(input_path: Path, output_path: Path) -> pd.DataFrame:
    steps = load_steps(input_path)
    steps_nonzero = steps.loc[steps["steps"] != 0].copy()

    daily = (
        steps_nonzero.groupby(["ID", "date"])["steps"]
        .agg(
            steps_variance="var",
            steps_maximum="max",
            steps_mean="mean",
        )
        .reset_index()
    )

    hour = pd.to_datetime(
        steps_nonzero["time"], format="%H:%M:%S", errors="coerce"
    ).dt.hour
    if hour.isna().any():
        hour = pd.to_datetime(steps_nonzero["time"], errors="coerce").dt.hour

    steps_nonzero = steps_nonzero.assign(hour=hour)
    hourly_var = (
        steps_nonzero.groupby(["ID", "date", "hour"], dropna=False)["steps"]
        .var()
        .reset_index()
        .dropna(axis=0)
    )
    hvar_mean = (
        hourly_var.groupby(["ID", "date"])["steps"]
        .mean()
        .reset_index()
        .rename(columns={"steps": "steps_hvar_mean"})
    )

    features = daily.merge(hvar_mean, how="left", on=["ID", "date"])
    features = features.loc[:, FINAL_COLUMNS]
    features = features.sort_values(["ID", "date"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False, encoding="utf-8-sig")
    return features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract original-study step-count features."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    features = build_step_features(args.input, args.output)
    print(f"Saved: {args.output}")
    print(f"Rows: {len(features):,}")
    print(f"IDs: {features['ID'].nunique():,}")
    print(f"Columns: {len(features.columns):,}")


if __name__ == "__main__":
    main()
