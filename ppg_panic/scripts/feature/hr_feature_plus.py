"""Append HR-based stress-proxy features to the existing HR feature table.

This script does not recompute the original-study HR features. It reads the
already generated hr_features.csv, calculates five 60-minute window features
from hr_preprocessed.csv, and saves the merged result as hr_features_plus.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_HR_INPUT = PROJECT_ROOT / "data" / "preprocessed" / "hr_preprocessed.csv"
DEFAULT_BASE_FEATURES = PROJECT_ROOT / "data" / "features" / "hr_features.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "features" / "hr_features_plus.csv"

WINDOW_MINUTES = 60
STRIDE_MINUTES = 30
MIN_VALID_HR_PER_WINDOW = 30

STRESS_PROXY_COLUMNS = [
    "win_HR_mean_max",
    "win_HR_std_mean",
    "win_HR_diff_std_mean",
    "high_HR_window_ratio",
    "longest_high_HR_duration",
]


def load_base_features(path: Path) -> pd.DataFrame:
    features = pd.read_csv(path, dtype={"ID": "string", "date": "string"})
    required = {"ID", "date"}
    missing = required - set(features.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")
    return features


def load_hr(path: Path) -> pd.DataFrame:
    hr = pd.read_csv(path, dtype={"ID": "string", "date": "string", "time": "string"})
    required = {"ID", "date", "time", "HR"}
    missing = required - set(hr.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")

    hr = hr.loc[:, ["ID", "date", "time", "HR"]].copy()
    hr["HR"] = pd.to_numeric(hr["HR"], errors="coerce")
    hr["date"] = pd.to_datetime(hr["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    hr["minute_index"] = time_to_minute_index(hr["time"])
    hr = hr.dropna(subset=["ID", "date", "minute_index"]).copy()
    hr["minute_index"] = hr["minute_index"].astype(int)
    return hr


def time_to_minute_index(time_values: pd.Series) -> pd.Series:
    parts = time_values.str.split(":", expand=True)
    if parts.shape[1] < 2:
        parsed = pd.to_datetime(time_values, errors="coerce")
        return parsed.dt.hour * 60 + parsed.dt.minute
    hour = pd.to_numeric(parts[0], errors="coerce")
    minute = pd.to_numeric(parts[1], errors="coerce")
    return hour * 60 + minute


def calculate_personal_high_hr_thresholds(hr: pd.DataFrame) -> pd.Series:
    hr_nonzero = hr.loc[hr["HR"].notna() & (hr["HR"] != 0)].copy()
    personal = hr_nonzero.groupby("ID")["HR"].agg(["mean", "std"])
    personal["std"] = personal["std"].fillna(0)
    return personal["mean"] + personal["std"]


def longest_true_run(values: list[bool]) -> int:
    longest = 0
    current = 0
    for value in values:
        if value:
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest


def calculate_stress_proxy_for_day(
    group: pd.DataFrame, high_hr_threshold: float
) -> dict[str, object]:
    participant_id = group["ID"].iat[0]
    date = group["date"].iat[0]

    day = group.loc[:, ["minute_index", "HR"]].copy()
    day["HR"] = day["HR"].replace(0, np.nan)
    minute_hr = day.groupby("minute_index")["HR"].mean()

    series = pd.Series(index=np.arange(1440), dtype="float64")
    series.loc[minute_hr.index] = minute_hr

    window_means: list[float] = []
    window_stds: list[float] = []
    window_diff_stds: list[float] = []
    high_windows: list[bool] = []

    for start in range(0, 1440 - WINDOW_MINUTES + 1, STRIDE_MINUTES):
        window = series.iloc[start : start + WINDOW_MINUTES]
        valid = window.dropna()
        if len(valid) < MIN_VALID_HR_PER_WINDOW:
            continue

        window_mean = float(valid.mean())
        window_std = float(valid.std(ddof=1)) if len(valid) > 1 else 0.0
        diff_std = float(window.diff().dropna().std(ddof=1))

        window_means.append(window_mean)
        window_stds.append(window_std)
        window_diff_stds.append(diff_std)
        high_windows.append(window_mean > high_hr_threshold)

    if not window_means:
        return {
            "ID": participant_id,
            "date": date,
            **{column: np.nan for column in STRESS_PROXY_COLUMNS},
        }

    high_run = longest_true_run(high_windows)
    longest_duration = 0
    if high_run > 0:
        longest_duration = WINDOW_MINUTES + (high_run - 1) * STRIDE_MINUTES

    return {
        "ID": participant_id,
        "date": date,
        "win_HR_mean_max": np.nanmax(window_means),
        "win_HR_std_mean": np.nanmean(window_stds),
        "win_HR_diff_std_mean": np.nanmean(window_diff_stds),
        "high_HR_window_ratio": float(np.mean(high_windows)),
        "longest_high_HR_duration": longest_duration,
    }


def calculate_stress_proxy_features(hr: pd.DataFrame) -> pd.DataFrame:
    thresholds = calculate_personal_high_hr_thresholds(hr)
    rows = []
    grouped = hr.groupby(["ID", "date"], sort=False)

    for (participant_id, _), group in tqdm(
        grouped, total=grouped.ngroups, desc="Calculating HR stress-proxy features"
    ):
        threshold = thresholds.get(participant_id, np.nan)
        if pd.isna(threshold):
            row = {
                "ID": participant_id,
                "date": group["date"].iat[0],
                **{column: np.nan for column in STRESS_PROXY_COLUMNS},
            }
        else:
            row = calculate_stress_proxy_for_day(group, float(threshold))
        rows.append(row)

    return pd.DataFrame(rows, columns=["ID", "date", *STRESS_PROXY_COLUMNS])


def build_hr_features_plus(
    hr_input_path: Path, base_features_path: Path, output_path: Path
) -> pd.DataFrame:
    base_features = load_base_features(base_features_path)
    hr = load_hr(hr_input_path)
    stress_proxy = calculate_stress_proxy_features(hr)

    features = base_features.merge(stress_proxy, how="left", on=["ID", "date"])
    features = features.sort_values(["ID", "date"]).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False, encoding="utf-8-sig")
    return features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Append five HR-based stress-proxy features to hr_features.csv."
    )
    parser.add_argument("--hr-input", type=Path, default=DEFAULT_HR_INPUT)
    parser.add_argument("--base-features", type=Path, default=DEFAULT_BASE_FEATURES)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    features = build_hr_features_plus(args.hr_input, args.base_features, args.output)
    print(f"Saved: {args.output}")
    print(f"Rows: {len(features):,}")
    print(f"IDs: {features['ID'].nunique():,}")
    print(f"Columns: {len(features.columns):,}")
    print("Added stress-proxy features:")
    for column in STRESS_PROXY_COLUMNS:
        print(f"- {column}")


if __name__ == "__main__":
    main()
