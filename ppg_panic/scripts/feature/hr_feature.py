"""Extract heart-rate features from preprocessed wearable HR data.

This script follows the original study code structure:
1. Daily HR statistics from non-zero HR values.
2. Daily mean of hourly HR variance from the full HR series.
3. HR interpolation for days with more than 12 hours of observed HR.
4. Cosinor circadian parameters and 1-day/2-day deltas.
5. Relative bandpower features from the interpolated daily HR series.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from CosinorPy import cosinor, cosinor1
from joblib import Parallel, delayed
from mne.time_frequency import psd_array_multitaper
from scipy.integrate import simpson
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "preprocessed" / "hr_preprocessed.csv"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "features" / "hr_features.csv"

SAMPLING_FREQUENCY = 1 / 60
COSINOR_PERIOD_MINUTES = 1440
MIN_VALID_HR_FOR_INTERPOLATION = 720
MIN_VALID_HR_FOR_COSINOR = 360

BAND_DEFINITIONS = {
    "bandpower(0.001-0.0005Hz)": (0.0005, 0.001),
    "bandpower(0.0005-0.0001Hz)": (0.0001, 0.0005),
    "bandpower(0.0001-0.00005Hz)": (0.00005, 0.0001),
    "bandpower(0.00005-0.00001Hz)": (0.00001, 0.00005),
}

FINAL_COLUMNS = [
    "ID",
    "date",
    "HR_var",
    "HR_max",
    "HR_mean",
    "HR_hvar_mean",
    "HR_acrophase",
    "HR_amplitude",
    "HR_mesor",
    "HR_acrophase_difference",
    "HR_acrophase_difference_2d",
    "HR_amplitude_difference",
    "HR_amplitude_difference_2d",
    "HR_mesor_difference",
    "HR_mesor_difference_2d",
    "bandpower(0.001-0.0005Hz)",
    "bandpower(0.0005-0.0001Hz)",
    "bandpower(0.0001-0.00005Hz)",
    "bandpower(0.00005-0.00001Hz)",
]


def load_hr(path: Path) -> pd.DataFrame:
    hr = pd.read_csv(path, dtype={"ID": "string", "date": "string", "time": "string"})
    required = {"ID", "date", "time", "HR"}
    missing = required - set(hr.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")

    hr = hr.loc[:, ["ID", "date", "time", "HR"]].copy()
    hr["HR"] = pd.to_numeric(hr["HR"], errors="coerce").fillna(0)
    hr["date"] = pd.to_datetime(hr["date"], errors="coerce").dt.strftime("%Y-%m-%d")
    hr = hr.dropna(subset=["ID", "date", "time"])
    hr = hr.sort_values(["ID", "date", "time"]).reset_index(drop=True)
    return hr


def calculate_daily_statistics(hr: pd.DataFrame) -> pd.DataFrame:
    hr_nonzero = hr.loc[hr["HR"] != 0].copy()

    daily = (
        hr_nonzero.groupby(["ID", "date"])["HR"]
        .agg(HR_var="var", HR_max="max", HR_mean="mean")
        .reset_index()
    )

    hour = pd.to_datetime(hr["time"], format="%H:%M:%S", errors="coerce").dt.hour
    if hour.isna().any():
        hour = pd.to_datetime(hr["time"], errors="coerce").dt.hour

    hr_with_hour = hr.assign(hour=hour)
    hourly_var = (
        hr_with_hour.groupby(["ID", "date", "hour"], dropna=False)["HR"]
        .var()
        .reset_index()
    )
    hvar_mean = (
        hourly_var.groupby(["ID", "date"])["HR"]
        .mean()
        .reset_index()
        .rename(columns={"HR": "HR_hvar_mean"})
    )

    daily = daily.merge(hvar_mean, how="left", on=["ID", "date"])
    return daily


def interpolate_hr_day(group: pd.DataFrame) -> pd.DataFrame | None:
    group = group.sort_values("time").reset_index(drop=True).copy()
    group["HR"] = group["HR"].replace(0, np.nan)
    if group["HR"].count() <= MIN_VALID_HR_FOR_INTERPOLATION:
        return None

    group["minute_index"] = np.arange(len(group))
    group["HR"] = group["HR"].interpolate(method="values", limit_direction="both")
    return group.loc[:, ["ID", "date", "time", "minute_index", "HR"]]


def interpolate_hr(hr: pd.DataFrame) -> pd.DataFrame:
    interpolated_days = []
    grouped = hr.groupby(["ID", "date"], sort=False)
    for _, group in tqdm(grouped, total=grouped.ngroups, desc="Interpolating HR"):
        interpolated = interpolate_hr_day(group)
        if interpolated is not None:
            interpolated_days.append(interpolated)

    if not interpolated_days:
        return pd.DataFrame(columns=["ID", "date", "time", "minute_index", "HR"])

    return pd.concat(interpolated_days, ignore_index=True)


def fit_cosinor_for_day(group: pd.DataFrame) -> dict[str, object] | None:
    group = group.sort_values("minute_index").reset_index(drop=True)
    if group["HR"].count() <= MIN_VALID_HR_FOR_COSINOR:
        return None

    x = group.index.to_numpy()
    y = group["HR"].to_numpy(dtype=float)
    try:
        values = cosinor1.fit_cosinor(
            x, y, period=COSINOR_PERIOD_MINUTES, plot_on=False
        )[3]["values"]
    except Exception:
        return None

    return {
        "ID": group["ID"].iat[0],
        "date": group["date"].iat[0],
        "HR_acrophase": cosinor.acrophase_to_hours(values[2]),
        "HR_amplitude": values[1],
        "HR_mesor": values[0],
    }


def calculate_cosinor(interpolated: pd.DataFrame) -> pd.DataFrame:
    rows = []
    grouped = interpolated.groupby(["ID", "date"], sort=False)
    for _, group in tqdm(grouped, total=grouped.ngroups, desc="Fitting cosinor"):
        row = fit_cosinor_for_day(group)
        if row is not None:
            rows.append(row)

    return pd.DataFrame(
        rows, columns=["ID", "date", "HR_acrophase", "HR_amplitude", "HR_mesor"]
    )


def calculate_cosinor_delta(circadian: pd.DataFrame) -> pd.DataFrame:
    if circadian.empty:
        return pd.DataFrame(
            columns=[
                "ID",
                "date",
                "HR_acrophase",
                "HR_amplitude",
                "HR_mesor",
                "HR_acrophase_difference",
                "HR_acrophase_difference_2d",
                "HR_amplitude_difference",
                "HR_amplitude_difference_2d",
                "HR_mesor_difference",
                "HR_mesor_difference_2d",
            ]
        )

    circadian = circadian.copy()
    circadian["date"] = pd.to_datetime(circadian["date"])
    delta_frames = []

    for participant_id, group in circadian.groupby("ID", sort=False):
        group = group.sort_values("date")
        full_dates = pd.DataFrame(
            {"date": pd.date_range(group["date"].min(), group["date"].max(), freq="D")}
        )
        merged = group.merge(full_dates, how="right", on="date")
        merged["ID"] = participant_id

        merged["HR_acrophase_difference"] = merged["HR_acrophase"].diff()
        merged["HR_acrophase_difference_2d"] = merged["HR_acrophase"].diff(periods=2)
        merged["HR_amplitude_difference"] = merged["HR_amplitude"].diff()
        merged["HR_amplitude_difference_2d"] = merged["HR_amplitude"].diff(periods=2)
        merged["HR_mesor_difference"] = merged["HR_mesor"].diff()
        merged["HR_mesor_difference_2d"] = merged["HR_mesor"].diff(periods=2)
        delta_frames.append(merged)

    delta = pd.concat(delta_frames, ignore_index=True)
    delta = delta.dropna(subset=["HR_acrophase"]).fillna(0)
    delta["date"] = delta["date"].dt.strftime("%Y-%m-%d")
    return delta


def relative_bandpower(values: Iterable[float], band: tuple[float, float]) -> float:
    data = pd.Series(values, dtype="float64").ffill().bfill().to_numpy()
    if len(data) < 2 or np.isnan(data).all():
        return np.nan

    psd, freqs = psd_array_multitaper(
        data,
        SAMPLING_FREQUENCY,
        adaptive=True,
        normalization="full",
        verbose=0,
    )
    if len(freqs) < 2:
        return np.nan

    freq_res = freqs[1] - freqs[0]
    low, high = band
    idx_band = np.logical_and(freqs >= low, freqs <= high)
    total_power = simpson(psd, dx=freq_res)
    if total_power == 0:
        return np.nan

    return simpson(psd[idx_band], dx=freq_res) / total_power


def calculate_bandpower_for_day(group: pd.DataFrame) -> dict[str, object] | None:
    group = group.sort_values("minute_index").reset_index(drop=True)
    if len(group) <= MIN_VALID_HR_FOR_COSINOR:
        return None

    row: dict[str, object] = {"ID": group["ID"].iat[0], "date": group["date"].iat[0]}
    for column, band in BAND_DEFINITIONS.items():
        row[column] = relative_bandpower(group["HR"], band)
    return row


def calculate_bandpower(interpolated: pd.DataFrame, n_jobs: int) -> pd.DataFrame:
    grouped_items = list(interpolated.groupby(["ID", "date"], sort=False))
    if n_jobs == 1:
        rows = [
            calculate_bandpower_for_day(group)
            for _, group in tqdm(grouped_items, desc="Calculating bandpower")
        ]
    else:
        try:
            rows = Parallel(n_jobs=n_jobs)(
                delayed(calculate_bandpower_for_day)(group)
                for _, group in tqdm(grouped_items, desc="Calculating bandpower")
            )
        except PermissionError:
            rows = [
                calculate_bandpower_for_day(group)
                for _, group in tqdm(
                    grouped_items, desc="Calculating bandpower sequentially"
                )
            ]
    rows = [row for row in rows if row is not None]
    return pd.DataFrame(rows, columns=["ID", "date", *BAND_DEFINITIONS.keys()])


def build_hr_features(input_path: Path, output_path: Path, n_jobs: int) -> pd.DataFrame:
    hr = load_hr(input_path)
    daily_statistics = calculate_daily_statistics(hr)
    interpolated = interpolate_hr(hr)
    circadian = calculate_cosinor(interpolated)
    circadian_delta = calculate_cosinor_delta(circadian)
    bandpower = calculate_bandpower(interpolated, n_jobs=n_jobs)

    features = daily_statistics.merge(circadian_delta, how="left", on=["ID", "date"])
    features = features.merge(bandpower, how="left", on=["ID", "date"])
    features = features.sort_values(["ID", "date"]).reset_index(drop=True)
    features = features.loc[:, FINAL_COLUMNS]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(output_path, index=False, encoding="utf-8-sig")
    return features


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract original-study HR features.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
        help="Parallel jobs for bandpower calculation. Default: 1.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    features = build_hr_features(args.input, args.output, args.n_jobs)
    print(f"Saved: {args.output}")
    print(f"Rows: {len(features):,}")
    print(f"IDs: {features['ID'].nunique():,}")
    print(f"Columns: {len(features.columns):,}")


if __name__ == "__main__":
    main()
