from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT_DIR / "data" / "raw" / "Lifestyle - Heart rate.xlsx"
OUTPUT_PATH = ROOT_DIR / "data" / "preprocessed" / "hr_preprocessed.csv"

EXCLUDED_IDS = {
    "SYM2-1-101",
    "SYM2-1-135",
    "SYM2-1-278",
    "SYM2-1-292",
    "SYM2-1-349",
    "SYM2-1-472",
    "SYM2-1-474",
    "SYM2-1-62",
    "SYM2-1-96",
    "SYM2-1-143",
    "SYM2-1-275",
    "SYM2-1-246",
    "SYM2-1-471",
    "SYM2-1-448",
    "SYM2-1-473",
}

PAPER_FINAL_COHORT_IDS = {
    "SYM2-1-285",
    "SYM2-1-288",
    "SYM2-1-301",
    "SYM2-1-309",
    "SYM2-1-325",
    "SYM2-1-327",
    "SYM2-1-330",
    "SYM2-1-337",
    "SYM2-1-341",
    "SYM2-1-347",
    "SYM2-1-353",
    "SYM2-1-355",
    "SYM2-1-357",
    "SYM2-1-363",
    "SYM2-1-366",
    "SYM2-1-370",
    "SYM2-1-381",
    "SYM2-1-384",
    "SYM2-1-396",
    "SYM2-1-399",
    "SYM2-1-401",
    "SYM2-1-403",
    "SYM2-1-405",
    "SYM2-1-409",
    "SYM2-1-412",
    "SYM2-1-420",
    "SYM2-1-422",
    "SYM2-1-425",
    "SYM2-1-438",
    "SYM2-1-445",
    "SYM2-1-476",
    "SYM2-1-477",
    "SYM2-1-478",
    "SYM2-1-562",
    "SYM2-1-563",
    "SYM2-1-566",
    "SYM2-1-573",
    "SYM2-1-574",
    "SYM2-1-579",
    "SYM2-1-597",
    "SYM2-1-610",
    "SYM2-1-633",
    "SYM2-1-634",
}


def load_raw_file(path: Path, sheet_name: str = "Sheet1") -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet_name)
    df.columns = [
        col.replace(" ", "_").replace("-", "_") if isinstance(col, str) else col
        for col in df.columns
    ]
    return df


def valid_ids_from_raw(
    path: Path,
    require_measure: bool = False,
    require_total_steps: bool = False,
) -> set[str]:
    df = load_raw_file(path)
    df = df[~df["Non_identifying_keys"].isin(EXCLUDED_IDS)]
    df = df[df["Measurement_types"].str.contains("Fitbit", na=False)]

    if "Units_of_measure" in df.columns:
        if "Heart rate" in path.name or "Step count" in path.name:
            df = df[df["Units_of_measure"].str.contains("1 minute increments", na=False)]
        elif "Sleep" in path.name:
            df = df[df["Units_of_measure"].str.contains("30-second increments", na=False)]

    if require_measure:
        df = df[df["Measure_(_1:_no_value)"].str.contains(",", regex=False, na=False)]

    if require_total_steps:
        df = df[df["Total_steps"] != 0]

    return set(df["Non_identifying_keys"].unique())


def get_wearable_cohort_ids() -> set[str]:
    hr_ids = valid_ids_from_raw(
        ROOT_DIR / "data" / "raw" / "Lifestyle - Heart rate.xlsx",
        require_measure=True,
    )
    sleep_ids = valid_ids_from_raw(ROOT_DIR / "data" / "raw" / "Lifestyle - Sleep.xlsx")
    step_ids = valid_ids_from_raw(
        ROOT_DIR / "data" / "raw" / "Lifestyle - Step count.xlsx",
        require_measure=True,
        require_total_steps=True,
    )
    return PAPER_FINAL_COHORT_IDS & hr_ids & sleep_ids & step_ids


def serialize_lifelog_data(df: pd.DataFrame) -> pd.DataFrame:
    minute_index = pd.date_range("2018-01-01", periods=1440, freq="1min")
    minute_columns = minute_index.strftime("%H:%M:%S")

    measure_values = df["Measure_(_1:_no_value)"].astype(str).str.split(",", expand=True)
    measure_values.columns = minute_columns

    merged = pd.concat(
        [df.drop(columns=["Units_of_measure", "Measure_(_1:_no_value)"]), measure_values],
        axis=1,
    )
    melted = merged.melt(
        id_vars=["Date", "Non_identifying_keys"],
        var_name="time",
        value_name="HR",
    )
    melted.columns = ["date", "ID", "time", "HR"]
    return melted


def main() -> None:
    hr = load_raw_file(RAW_PATH)
    wearable_cohort_ids = get_wearable_cohort_ids()

    hr = hr[~hr["Non_identifying_keys"].isin(EXCLUDED_IDS)]
    hr = hr[hr["Non_identifying_keys"].isin(wearable_cohort_ids)]
    hr = hr[~hr["Units_of_measure"].str.contains("15 minute increments", na=False)]
    hr = hr[~hr["Measurement_types"].str.contains("MI-BAND|User", na=False)]
    hr = hr[hr["Measure_(_1:_no_value)"].str.contains(",", regex=False, na=False)]
    hr = hr[hr["Average_heart_rate"] != 0]

    hr = hr.drop(columns=["Average_heart_rate", "Measurement_types"])
    hr = hr.reset_index(drop=True)

    hr_preprocessed = serialize_lifelog_data(hr)
    hr_preprocessed.loc[hr_preprocessed["HR"] == "-1", "HR"] = "0"
    hr_preprocessed = hr_preprocessed.fillna("0")
    hr_preprocessed["date"] = pd.to_datetime(hr_preprocessed["date"]).dt.strftime("%Y-%m-%d")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    hr_preprocessed.to_csv(OUTPUT_PATH, index=False)

    print(f"saved: {OUTPUT_PATH}")
    print(f"rows: {len(hr_preprocessed)}")
    print(f"ids: {hr_preprocessed['ID'].nunique()}")
    print(f"dates: {hr_preprocessed[['ID', 'date']].drop_duplicates().shape[0]}")


if __name__ == "__main__":
    main()
