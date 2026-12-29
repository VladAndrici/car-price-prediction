# Car Price Prediction

Proiect de regresie pentru estimarea prețului mașinilor second-hand (`priceUSD`) pe baza setului `data/cars.csv` (~56k înregistrări), folosind un pipeline modular în `scikit-learn` (`ColumnTransformer` + `Pipeline`) și `joblib`.

## Structura proiectului
- `data/cars.csv` – setul de date brut
- `notebooks/01_eda.ipynb` – analiză exploratorie, feature engineering și comparație modele
- `src/data_cleaning.py` – curățare coloane, valori lipsă și extreme
- `src/feature_engineering.py` – `car_age`, `mileage_per_year`, `engine_volume_liters`, `is_newer_car`, `is_high_mileage`, `brand_model`
- `src/data_preprocessing.py` – `SimpleImputer`, `StandardScaler`, `OneHotEncoder`
- `src/model_training.py` – antrenare `RandomForestRegressor` și salvare în `models/car_price_model.joblib`
- `src/model_evaluation.py` – MAE, MSE, RMSE, R² și exemple real vs estimat
- `src/model_comparison.py` – benchmark pe același split (`80/20`)
- `models/car_price_model.joblib` – modelul final salvat

## Rularea proiectului
```bash
pip install -r requirements.txt
python src/model_training.py
python src/model_evaluation.py
python src/model_comparison.py
```

## Comparația modelelor
| Model | MAE (USD) | MSE | RMSE (USD) | R² |
|---|---:|---:|---:|---:|
| RandomForestRegressor | 1110.35 | 8550451.98 | 2924.12 | 0.8758 |
| DecisionTreeRegressor | 1379.21 | 14607713.87 | 3822.00 | 0.7878 |
| GradientBoostingRegressor | 1523.58 | 9080492.59 | 3013.39 | 0.8681 |
| LinearRegression | 2003.58 | 17082352.66 | 4133.08 | 0.7518 |

## Decizia finală
Am ales **RandomForestRegressor** (`MAE = 1,110.35 USD`, `RMSE = 2,924.12 USD`, `R² = 0.8758`), deoarece captează cel mai bine relațiile neliniare și interacțiunile dintre marcă/model, vechime și rulaj.
