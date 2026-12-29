from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

CURRENT_YEAR = 2026

TEXT_COLUMNS = [
    "make",
    "model",
    "condition",
    "fuel_type",
    "color",
    "transmission",
    "drive_unit",
    "segment",
]


def clean_cars_data(df: pd.DataFrame) -> pd.DataFrame:
    """Curăță coloanele, valorile lipsă și extremele din setul cars.csv."""
    cleaned = df.copy()

    # Standardizare nume coloane
    cleaned = cleaned.rename(
        columns={
            "mileage(kilometers)": "mileage_km",
            "volume(cm3)": "volume_cm3",
        }
    )
    cleaned.columns = [col.strip() for col in cleaned.columns]

    # Elimină rândurile fără țintă sau fără identificatori de bază
    cleaned = cleaned.dropna(subset=["priceUSD", "year", "make", "model"]).copy()
    cleaned = cleaned[cleaned["priceUSD"] > 0].copy()

    # Filtrează ani și kilometraje imposibile
    cleaned = cleaned[(cleaned["year"] >= 1950) & (cleaned["year"] <= CURRENT_YEAR)].copy()
    cleaned["mileage_km"] = pd.to_numeric(cleaned["mileage_km"], errors="coerce")
    cleaned = cleaned.dropna(subset=["mileage_km"]).copy()
    cleaned = cleaned[cleaned["mileage_km"] >= 0].copy()

    # Capare valori extreme (păstrează distribuția reală fără erori de tastare extreme)
    cleaned["priceUSD"] = cleaned["priceUSD"].clip(upper=150000)
    cleaned["mileage_km"] = cleaned["mileage_km"].clip(upper=1000000)

    cleaned["volume_cm3"] = pd.to_numeric(cleaned["volume_cm3"], errors="coerce")
    cleaned.loc[
        (cleaned["volume_cm3"] < 500) | (cleaned["volume_cm3"] > 8000),
        "volume_cm3",
    ] = np.nan

    # Curățare text categoric
    for col in TEXT_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = (
                cleaned[col]
                .fillna("unknown")
                .astype(str)
                .str.strip()
                .str.lower()
                .replace({"": "unknown", "nan": "unknown", "none": "unknown"})
            )

    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    return cleaned


def load_and_clean_data(csv_path: str | Path = "data/cars.csv") -> pd.DataFrame:
    raw_df = pd.read_csv(csv_path)
    return clean_cars_data(raw_df)
