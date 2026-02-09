import pandas as pd
from config import TARGET
from pathlib import Path

def load_data(path):
    df = pd.read_csv(path)

    df = df.apply(pd.to_numeric, errors="coerce")

    return df


def basic_cleaning(df: pd.DataFrame):

    print("\n========== DATA CLEANING ==========")

    REPORT_DIR = Path("reports")
    REPORT_DIR.mkdir(exist_ok=True)

    rows_before = len(df)

    # ====================================
    #  DUPLICATES
    # ====================================
    duplicates = df[df.duplicated()]

    duplicates.to_csv("reports/removed_duplicates.csv", index=False)

    df = df.drop_duplicates()

    print(f"Removed duplicates: {len(duplicates)}")


    # ====================================
    # BMI OUTLIERS
    # ====================================
    bmi_outliers = df[(df["BMI"] <= 10) | (df["BMI"] >= 80)]

    bmi_outliers.to_csv("reports/removed_bmi_outliers.csv", index=False)

    df = df[(df["BMI"] > 10) & (df["BMI"] < 80)]

    print(f"Removed unrealistic BMI rows: {len(bmi_outliers)}")


    # ====================================
    #  CLIP HEALTH DAYS
    # ====================================
    df["MentHlth"] = df["MentHlth"].clip(0, 30)
    df["PhysHlth"] = df["PhysHlth"].clip(0, 30)


    # ====================================
    #  MISSING
    # ====================================
    missing_rows = df[df.isna().any(axis=1)]

    missing_rows.to_csv("reports/removed_missing.csv", index=False)

    df = df.dropna()

    print(f"Removed missing rows: {len(missing_rows)}")


    # ====================================
    # FINAL SUMMARY
    # ====================================
    rows_after = len(df)

    removed = rows_before - rows_after

    print("\n========== CLEANING SUMMARY ==========")
    print(f"Rows before: {rows_before}")
    print(f"Rows after : {rows_after}")
    print(f"Total removed: {removed}")
    print(f"Removal rate: {removed/rows_before:.2%}")

    with open("reports/data_cleaning_summary.txt", "w") as f:
        f.write(f"""
           Rows before: {rows_before}
           Rows after: {rows_after}
           Total removed: {removed}
           Removal rate: {removed/rows_before:.2%}
        """)

    df = df.reset_index(drop=True)

    return df