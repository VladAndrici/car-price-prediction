from __future__ import annotations

import numpy as np
import pandas as pd

CURRENT_YEAR = 2026


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Adaugă caracteristici derivate utile pentru estimarea prețului."""
    feat = df.copy()

    feat["car_age"] = (CURRENT_YEAR - feat["year"]).clip(lower=0)
    feat["mileage_per_year"] = feat["mileage_km"] / np.maximum(feat["car_age"], 1)
    feat["engine_volume_liters"] = feat["volume_cm3"] / 1000.0
    feat["is_newer_car"] = (feat["year"] >= 2012).astype(int)
    feat["is_high_mileage"] = (feat["mileage_km"] >= 250000).astype(int)
    feat["brand_model"] = (
        feat["make"].astype(str).str.strip() + "_" + feat["model"].astype(str).str.strip()
    )

    return feat
