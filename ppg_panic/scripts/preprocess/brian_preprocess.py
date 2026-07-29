from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT_DIR / "data" / "raw" / "22 Biological rhythms.xlsx"
OUTPUT_PATH = ROOT_DIR / "data" / "preprocessed" / "brian_preprocessed.csv"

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

BRIAN_COLUMN = "1.Biological Rhythms Rating Scale 1 Hidden Group Summation"


def load_raw_file(path: Path, sheet_name: str = "Sheet1") -> pd.DataFrame:
    return pd.read_excel(path, sheet_name=sheet_name)


def main() -> None:
    brian = load_raw_file(RAW_PATH)

    required_columns = {"Non-identifying keys", BRIAN_COLUMN}
    missing_columns = required_columns - set(brian.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    brian = brian.loc[:, ["Non-identifying keys", BRIAN_COLUMN]].copy()
    brian = brian.rename(
        columns={"Non-identifying keys": "ID", BRIAN_COLUMN: "BRIAN"}
    )
    brian = brian[~brian["ID"].isin(EXCLUDED_IDS)]
    brian = brian.dropna(subset=["BRIAN"])
    brian = brian.drop_duplicates(["ID"], keep="first")
    brian["BRIAN"] = pd.to_numeric(brian["BRIAN"], errors="coerce")
    brian = brian.dropna(subset=["BRIAN"])
    brian = brian.sort_values("ID").reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    brian.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"saved: {OUTPUT_PATH}")
    print(f"rows: {len(brian)}")
    print(f"ids: {brian['ID'].nunique()}")
    print(f"missing BRIAN: {brian['BRIAN'].isna().sum()}")


if __name__ == "__main__":
    main()
