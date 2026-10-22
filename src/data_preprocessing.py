"""Loading and basic cleaning utilities for the cardiovascular dataset."""
from pathlib import Path
import pandas as pd

EXPECTED_COLUMNS = {
    "age", "gender", "height", "weight", "ap_hi", "ap_lo",
    "cholesterol", "gluc", "smoke", "alco", "active", "cardio"
}


def load_data(path: str | Path) -> pd.DataFrame:
    """Load the semicolon-separated dataset and validate required columns."""
    df = pd.read_csv(path, sep=";")
    missing = EXPECTED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicates, validate required values, and create age_years."""
    data = df.drop_duplicates().copy()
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
    )
    return data.loc[valid].copy()
