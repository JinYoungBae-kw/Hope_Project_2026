from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT_DIR / "data" / "raw" / "Basic research participation information.xlsx"
OUTPUT_PATH = ROOT_DIR / "data" / "preprocessed" / "age_preprocessed.csv"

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


def load_raw_file(path: Path, sheet_name: str = "Sheet1") -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=sheet_name)


def calculate_age(birth: pd.Timestamp, reference_date: pd.Timestamp) -> int | None:
    if pd.isna(birth) or pd.isna(reference_date):
        return None
    years = reference_date.year - birth.year
    if (reference_date.month, reference_date.day) < (birth.month, birth.day):
        years -= 1
    return years


def main() -> None:
    demographic = load_raw_file(RAW_PATH)

    required_columns = {
        "Non-identifying keys",
        "Date of birth",
        "Date of study consent",
    }
    missing_columns = required_columns - set(demographic.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    age = demographic.loc[
        :, ["Non-identifying keys", "Date of birth", "Date of study consent"]
    ].copy()
    age = age.rename(
        columns={
            "Non-identifying keys": "ID",
            "Date of birth": "birth_date",
            "Date of study consent": "consent_date",
        }
    )
    age = age[~age["ID"].isin(EXCLUDED_IDS)]
    age = age.drop_duplicates(["ID"], keep="first")
    age["birth_date"] = pd.to_datetime(
        age["birth_date"].astype("Int64").astype(str), format="%Y%m%d", errors="coerce"
    )
    age["consent_date"] = pd.to_datetime(age["consent_date"], errors="coerce")
    age["age"] = age.apply(
        lambda row: calculate_age(row["birth_date"], row["consent_date"]), axis=1
    )
    age = age.dropna(subset=["age"])
    age["age"] = age["age"].astype(int)
    age = age.loc[:, ["ID", "age"]].sort_values("ID").reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    age.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"saved: {OUTPUT_PATH}")
    print(f"rows: {len(age)}")
    print(f"ids: {age['ID'].nunique()}")
    print(f"missing age: {age['age'].isna().sum()}")


if __name__ == "__main__":
    main()
