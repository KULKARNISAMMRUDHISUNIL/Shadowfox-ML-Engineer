"""
Car Selling Price Prediction - training script.

Compares several regression models with repeated cross-validation, picks the
one with the lowest RMSE, reports a hold-out test score, then refits on all
data and saves it to model.joblib for the Streamlit app (app.py).

Prices are in lakhs of rupees (1 lakh = 100,000 INR).
Run:  python train.py
"""
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (GradientBoostingRegressor, RandomForestRegressor,
                              VotingRegressor)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import (RepeatedKFold, cross_validate,
                                     train_test_split)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (FunctionTransformer, OneHotEncoder,
                                   StandardScaler)
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")
RANDOM_STATE = 42

# Listings go up to model year 2018, so "years of service" is measured
# from 2019 (the year the data was collected).
REFERENCE_YEAR = 2019

SKEWED = ["Present_Price", "Kms_Driven"]          # log-transformed, then scaled
NUMERIC = ["Years_Of_Service", "Owner"]
CATEGORICAL = ["Fuel_Type", "Seller_Type", "Transmission"]
FEATURES = SKEWED + NUMERIC + CATEGORICAL
TARGET = "Selling_Price"


def load_data(path="car_data.csv"):
    df = pd.read_csv(path)
    df["Car_Name"] = df["Car_Name"].str.strip()
    df = df.drop_duplicates().reset_index(drop=True)
    df["Years_Of_Service"] = REFERENCE_YEAR - df["Year"]
    return df


def make_preprocessor():
    log_scale = Pipeline([("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                          ("scale", StandardScaler())])
    return ColumnTransformer([
        ("log", log_scale, SKEWED),
        ("num", StandardScaler(), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CATEGORICAL),
    ])


def log_target(model):
    """Fit on log(price): prices are right-skewed and depreciation is multiplicative."""
    return TransformedTargetRegressor(regressor=model, func=np.log1p, inverse_func=np.expm1)


def xgb(depth=3):
    return XGBRegressor(n_estimators=600, learning_rate=0.03, max_depth=depth,
                        random_state=RANDOM_STATE, verbosity=0)


def candidate_models():
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.001, max_iter=10000),
        "Random Forest": RandomForestRegressor(n_estimators=400, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
        "XGBoost": xgb(4),
        # Linear model extrapolates well to rare expensive cars; XGBoost captures
        # non-linear effects on typical cars. A 2:1 blend gets the best of both.
        "Linear + XGBoost Ensemble": VotingRegressor(
            [("linear", LinearRegression()), ("xgb", xgb(3))], weights=[2, 1]),
    }
    return {name: Pipeline([("prep", make_preprocessor()), ("model", log_target(m))])
            for name, m in models.items()}


def compare_models(X, y):
    cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE)
    rows = []
    for name, pipe in candidate_models().items():
        s = cross_validate(pipe, X, y, cv=cv, n_jobs=-1,
                           scoring=("r2", "neg_mean_absolute_error", "neg_root_mean_squared_error"))
        rows.append({"Model": name,
                     "CV R2": s["test_r2"].mean(),
                     "CV R2 std": s["test_r2"].std(),
                     "CV MAE": -s["test_neg_mean_absolute_error"].mean(),
                     "CV RMSE": -s["test_neg_root_mean_squared_error"].mean()})
    return pd.DataFrame(rows).sort_values("CV RMSE").reset_index(drop=True)


def main():
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    print(f"Rows after removing duplicates: {len(df)}")

    results = compare_models(X, y)
    print("\nRepeated 5-fold cross-validation (5 repeats), prices in lakhs:")
    print(results.round(3).to_string(index=False))

    best_name = results.iloc[0]["Model"]
    model = candidate_models()[best_name]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)
    pred = model.fit(X_train, y_train).predict(X_test)
    metrics = {"model": best_name,
               "cv_r2": results.iloc[0]["CV R2"], "cv_mae": results.iloc[0]["CV MAE"],
               "cv_rmse": results.iloc[0]["CV RMSE"],
               "test_r2": r2_score(y_test, pred),
               "test_mae": mean_absolute_error(y_test, pred),
               "test_rmse": float(np.sqrt(mean_squared_error(y_test, pred)))}
    print(f"\nSelected: {best_name}")
    print(f"Hold-out test  R2={metrics['test_r2']:.3f}  MAE={metrics['test_mae']:.3f}  "
          f"RMSE={metrics['test_rmse']:.3f}")

    model.fit(X, y)   # refit on all data for deployment
    joblib.dump({"pipeline": model, "features": FEATURES,
                 "reference_year": REFERENCE_YEAR, "metrics": metrics}, "model.joblib")
    results.to_csv("model_comparison.csv", index=False)
    with open("metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("Saved model.joblib, model_comparison.csv, metrics.json")


if __name__ == "__main__":
    main()
