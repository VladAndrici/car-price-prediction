from __future__ import annotations

from pathlib import Path
import sys
import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_cleaning import load_and_clean_data
from src.data_preprocessing import TARGET_COLUMN, build_preprocessor
from src.feature_engineering import add_features


def train_and_save_model(
    data_path: str | Path = "data/cars.csv",
    model_path: str | Path = "models/car_price_model.joblib",
) -> Pipeline:
    df = load_and_clean_data(ROOT_DIR / data_path if not Path(data_path).is_absolute() else data_path)
    df = add_features(df)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            (
                "model",
                RandomForestRegressor(
                    n_estimators=120,
                    max_depth=25,
                    min_samples_leaf=2,
                    n_jobs=-1,
                    random_state=42,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    rmse = mse**0.5
    r2 = r2_score(y_test, preds)

    out_path = ROOT_DIR / model_path if not Path(model_path).is_absolute() else Path(model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, out_path)

    print(f"Model salvat în: {out_path}")
    print(f"MAE:  {mae:,.2f} USD")
    print(f"MSE:  {mse:,.2f}")
    print(f"RMSE: {rmse:,.2f} USD")
    print(f"R2:   {r2:.4f}")
    return pipeline


if __name__ == "__main__":
    train_and_save_model()
