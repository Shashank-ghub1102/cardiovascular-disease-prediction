"""Loading and basic cleaning utilities for the cardiovascular dataset."""
from pathlib import Path
import pandas as pd

EXPECTED_COLUMNS = {
    "age", "gender", "height", "weight", "ap_hi", "ap_lo",
    "cholesterol", "gluc", "smoke", "alco", "active", "cardio"
}
NUMERIC_COLUMNS = EXPECTED_COLUMNS


def load_data(path: str | Path) -> pd.DataFrame:
    """Load the semicolon-separated dataset and validate its schema and target."""
    df = pd.read_csv(path, sep=";")
    missing = EXPECTED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Dataset contains no records.")
    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    target_values = set(df["cardio"].dropna().unique())
    if not target_values.issubset({0, 1}):
        raise ValueError("Target 'cardio' must contain only binary values 0 and 1.")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicates, remove invalid measurements, and create age_years."""
    missing = EXPECTED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    data = df.copy()
    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.drop_duplicates().copy()
    data["age_years"] = data["age"] / 365.25
    data = data.drop(columns=[c for c in ["id", "age"] if c in data.columns])
    data = data.dropna(subset=[
        "height", "weight", "ap_hi", "ap_lo", "cardio", "age_years",
        "gender", "cholesterol", "gluc", "smoke", "alco", "active"
    ])
    valid = (
        data["height"].between(120, 220)
        & data["weight"].between(30, 200)
        & data["ap_hi"].between(60, 240)
        & data["ap_lo"].between(40, 200)
        & (data["ap_hi"] >= data["ap_lo"])
        & data["cardio"].isin([0, 1])
    )
    cleaned = data.loc[valid].copy()
    if cleaned.empty:
        raise ValueError("No records remain after cleaning; inspect dataset and filters.")
    cleaned["cardio"] = cleaned["cardio"].astype(int)
    if cleaned["cardio"].nunique() != 2:
        raise ValueError("Both target classes (0 and 1) must remain after cleaning.")
    return cleaned
