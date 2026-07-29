from pathlib import Path

import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[2]
RAW_PATH = ROOT_DIR / "data" / "raw" / "27 Childhood Trauma.xlsx"
OUTPUT_PATH = ROOT_DIR / "data" / "preprocessed" / "ctq_preprocessed.csv"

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

CTQ_COLUMNS = {
    "2.Childhood Trauma Scale Factor 2. Total Physical Abuse Scores": "CTQ_2",
    "4.Childhood Trauma Scale Factor 4. Emotional Abuse Scores Summed": "CTQ_4",
    "5.Childhood Trauma Scale Factor 5. Physical Neglect Scores Summed": "CTQ_5",
}


def load_raw_file(path: Path, sheet_name: str = "Sheet1") -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=sheet_name)
    return df


def main() -> None:
    ctq = load_raw_file(RAW_PATH)

    required_columns = {"Non-identifying keys", *CTQ_COLUMNS.keys()}
    missing_columns = required_columns - set(ctq.columns)
    if missing_columns:
        raise ValueError(f"Missing required columns: {sorted(missing_columns)}")

    ctq = ctq.loc[:, ["Non-identifying keys", *CTQ_COLUMNS.keys()]].copy()
    ctq = ctq.rename(columns={"Non-identifying keys": "ID", **CTQ_COLUMNS})
    ctq = ctq[~ctq["ID"].isin(EXCLUDED_IDS)]

    score_columns = list(CTQ_COLUMNS.values())
    ctq = ctq.dropna(subset=score_columns, how="all")
    ctq = ctq.drop_duplicates(["ID"], keep="first")

    for column in score_columns:
        ctq[column] = pd.to_numeric(ctq[column], errors="coerce")

    ctq = ctq.dropna(subset=score_columns, how="all")
    ctq = ctq.loc[:, ["ID", *score_columns]].sort_values("ID").reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ctq.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print(f"saved: {OUTPUT_PATH}")
    print(f"rows: {len(ctq)}")
    print(f"ids: {ctq['ID'].nunique()}")
    print("missing counts:")
    print(ctq[score_columns].isna().sum().to_string())


if __name__ == "__main__":
    main()
