from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT_DIR / "data" / "raw" / "5 Trait anxiety.xlsx"
OUTPUT_PATH = ROOT_DIR / "data" / "preprocessed" / "stai_preprocessed.csv"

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

STAI_COLUMN = "1.Sum Anxiety Scale Group 1 scores"


def load_raw_file(path: Path, sheet_name: str = "Sheet1") -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=sheet_name)


def main() -> None:
    stai = load_raw_file(RAW_PATH)

    required_columns = {"Non-identifying keys", STAI_COLUMN}
    missing_columns = required_columns - set(stai.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    stai = stai.loc[:, ["Non-identifying keys", STAI_COLUMN]].copy()
    stai = stai.rename(
        columns={"Non-identifying keys": "ID", STAI_COLUMN: "STAI_X2"}
    )
    stai = stai[~stai["ID"].isin(EXCLUDED_IDS)]
    stai = stai.dropna(subset=["STAI_X2"])
    stai = stai.drop_duplicates(["ID"], keep="first")
    stai["STAI_X2"] = pd.to_numeric(stai["STAI_X2"], errors="coerce")
    stai = stai.dropna(subset=["STAI_X2"])
    stai = stai.sort_values("ID").reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    stai.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"saved: {OUTPUT_PATH}")
    print(f"rows: {len(stai)}")
    print(f"ids: {stai['ID'].nunique()}")
    print(f"missing STAI_X2: {stai['STAI_X2'].isna().sum()}")


if __name__ == "__main__":
    main()
