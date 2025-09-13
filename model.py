# model.py
import pandas as pd
import numpy as np
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score

try:
    from xgboost import XGBRegressor
    xgboost_available = True
except ImportError:
    xgboost_available = False

# -------------------
# Load and preprocess data
# -------------------
def load_and_preprocess_data(file_path="merged.csv"):
    df = pd.read_csv(file_path)
    df["observation_date"] = pd.to_datetime(df["observation_date"])

    # Fill missing IORB values with interpolation
    if "IORB" in df.columns:
        df["IORB"] = df["IORB"].interpolate(method="linear", limit_direction="both")

    # Drop rows where target (SOFR) is missing
    ml_df = df.dropna(subset=["SOFR"]).copy()

    # Extract date features
    ml_df["year"] = ml_df["observation_date"].dt.year
    ml_df["month"] = ml_df["observation_date"].dt.month
    ml_df["day"] = ml_df["observation_date"].dt.day

    X = ml_df[["DFF", "DFEDTARU", "DFEDTARL", "IORB", "year", "month", "day"]]
    y = ml_df["SOFR"]

    return X, y

# -------------------
# Train and evaluate
# -------------------
def evaluate_model(X, y, model_name="Linear Regression"):
    models = {
        "Linear Regression": LinearRegression(),
        "Polynomial Regression": Pipeline([
            ("poly", PolynomialFeatures(degree=3, include_bias=False)),
            ("linear", LinearRegression())
        ]),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(n_estimators=200, random_state=42),
        "AdaBoost": AdaBoostRegressor(n_estimators=200, random_state=42),
    }

    if xgboost_available:
        models["XGBoost"] = XGBRegressor(n_estimators=200, random_state=42)

    if model_name not in models:
        raise ValueError(f"Unknown model '{model_name}'.")

    model = models[model_name]
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    y_pred_cv = cross_val_predict(model, X, y, cv=kf)

    rmse = np.sqrt(mean_squared_error(y, y_pred_cv))
    r2 = r2_score(y, y_pred_cv)

    return {
        "rmse": rmse,
        "r2": r2,
        "actual": y,
        "predicted": y_pred_cv
    }
