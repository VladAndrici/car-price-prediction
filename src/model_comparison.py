from __future__ import annotations

from pathlib import Path
import sys
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.data_cleaning import load_and_clean_data
from src.data_preprocessing import TARGET_COLUMN, build_preprocessor
from src.feature_engineering import add_features


def compare_models(data_path: str | Path = "data/cars.csv") -> pd.DataFrame:
    df = load_and_clean_data(ROOT_DIR / data_path if not Path(data_path).is_absolute() else data_path)
    df = add_features(df)

    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    candidates = {
        "LinearRegression": LinearRegression(),
        "DecisionTreeRegressor": DecisionTreeRegressor(max_depth=15, random_state=42),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=120,
            max_depth=25,
            min_samples_leaf=2,
            n_jobs=-1,
            random_state=42,
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(random_state=42),
    }

    results = []
    preprocessor = build_preprocessor()

    for name, estimator in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)

        mse = mean_squared_error(y_test, preds)
        results.append(
            {
                "Model": name,
                "MAE": round(mean_absolute_error(y_test, preds), 2),
                "MSE": round(mse, 2),
                "RMSE": round(mse**0.5, 2),
                "R2": round(r2_score(y_test, preds), 4),
            }
        )

    results_df = pd.DataFrame(results).sort_values(by="MAE", ascending=True).reset_index(drop=True)
    print("=== Comparație modele (ordonat după MAE) ===")
    print(results_df.to_string(index=False))
    return results_df


if __name__ == "__main__":
    compare_models()
