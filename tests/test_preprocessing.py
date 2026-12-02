import pandas as pd
import pytest

from src.data_preprocessing import load_data, clean_data


def sample_frame():
    return pd.DataFrame({
        "id": [1, 2, 3, 4],
        "age": [45 * 365, 50 * 365, 55 * 365, 60 * 365],
        "gender": [1, 2, 1, 2],
        "height": [170, 165, 180, 175],
        "weight": [70, 65, 85, 80],
        "ap_hi": [120, 130, 140, 150],
        "ap_lo": [80, 85, 90, 95],
        "cholesterol": [1, 1, 2, 2],
        "gluc": [1, 1, 1, 2],
        "smoke": [0, 0, 1, 0],
        "alco": [0, 0, 0, 1],
        "active": [1, 1, 1, 0],
        "cardio": [0, 1, 0, 1],
    })


def test_clean_data_removes_id_converts_age_and_keeps_binary_target():
    cleaned = clean_data(sample_frame())
    assert "id" not in cleaned.columns
    assert "age" not in cleaned.columns
    assert "age_years" in cleaned.columns
    assert cleaned["cardio"].isin([0, 1]).all()
    assert len(cleaned) == 4


def test_clean_data_removes_invalid_blood_pressure():
    frame = sample_frame()
    frame.loc[0, "ap_hi"] = 70
    frame.loc[0, "ap_lo"] = 100
    cleaned = clean_data(frame)
    assert len(cleaned) == 3


def test_clean_data_removes_duplicate_rows():
    frame = pd.concat([sample_frame(), sample_frame().iloc[[0]]], ignore_index=True)
    cleaned = clean_data(frame)
    assert len(cleaned) == 4


def test_load_data_requires_semicolon_schema(tmp_path):
    path = tmp_path / "cardio_train.csv"
    sample_frame().to_csv(path, sep=";", index=False)
    loaded = load_data(path)
    assert len(loaded) == 4


def test_load_data_rejects_non_binary_target(tmp_path):
    frame = sample_frame()
    frame.loc[0, "cardio"] = 2
    path = tmp_path / "invalid.csv"
    frame.to_csv(path, sep=";", index=False)
    with pytest.raises(ValueError, match="binary"):
        load_data(path)
