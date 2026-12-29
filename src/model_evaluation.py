from __future__ import annotations

from pathlib import Path
import sys
import joblib
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_cleaning import load_and_clean_data
from src.data_preprocessing import TARGET_COLUMN
from src.feature_engineering import add_features


def evaluate_model(
    data_path: str | Path = "data/cars.csv",
    model_path: str | Path = "models/car_price_model.joblib",
    n_samples: int = 10,
) -> None:
    df = load_and_clean_data(ROOT_DIR / data_path if not Path(data_path).is_absolute() else data_path)
    df = add_features(df)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    mdl_path = ROOT_DIR / model_path if not Path(model_path).is_absolute() else Path(model_path)
    model = joblib.load(mdl_path)

    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    rmse = mse**0.5
    r2 = r2_score(y_test, preds)

    print("=== Evaluare model final (set de test 20%) ===")
    print(f"MAE:  {mae:,.2f} USD")
    print(f"MSE:  {mse:,.2f}")
    print(f"RMSE: {rmse:,.2f} USD")
    print(f"R2:   {r2:.4f}")

    preview = pd.DataFrame(
        {
            "make": X_test["make"].values,
            "model": X_test["model"].values,
            "year": X_test["year"].values,
            "pret_real": y_test.values,
            "pret_estimat": preds.round(0),
        }
    )
    preview["eroare_abs"] = (preview["pret_real"] - preview["pret_estimat"]).abs()

    print(f"\nExemple ({n_samples} mașini):")
    print(preview.head(n_samples).to_string(index=False))


if __name__ == "__main__":
    evaluate_model()
