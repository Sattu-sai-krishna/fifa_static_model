"""
train.py
--------
Trains and compares multiple regression models to predict a player's
'overall' rating from their attributes. Saves the best model + encoders.

Run:
    python src/train.py
"""

import joblib
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

from data_loader import load_data
from feature_engineering import build_features

MODELS_DIR = "models"


def evaluate(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    return {"MAE": round(mae, 3), "RMSE": round(rmse, 3), "R2": round(r2, 4)}


def main():
    print("Loading data...")
    df = load_data()
    X, y, encoders, feature_cols = build_features(df, fit=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    models = {
        "LinearRegression": LinearRegression(),
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_depth=12, min_samples_leaf=2,
            random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.9, random_state=42,
            n_jobs=-1
        ),
    }

    results = {}
    trained_models = {}

    print("\nTraining models...\n")
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        metrics = evaluate(y_test, preds)
        results[name] = metrics
        trained_models[name] = model
        print(f"{name:16s} -> MAE: {metrics['MAE']:6.3f} | RMSE: {metrics['RMSE']:6.3f} | R2: {metrics['R2']:.4f}")

    # Pick the best model by lowest RMSE
    best_name = min(results, key=lambda k: results[k]["RMSE"])
    best_model = trained_models[best_name]
    print(f"\nBest model: {best_name}")

    import os
    os.makedirs(MODELS_DIR, exist_ok=True)

    joblib.dump(best_model, f"{MODELS_DIR}/best_model.joblib")
    joblib.dump(encoders, f"{MODELS_DIR}/encoders.joblib")
    joblib.dump(feature_cols, f"{MODELS_DIR}/feature_cols.joblib")

    with open(f"{MODELS_DIR}/metrics.json", "w") as f:
        json.dump({"best_model": best_name, "results": results}, f, indent=2)

    # Feature importance (for tree models) - useful for README / interview talking points
    if hasattr(best_model, "feature_importances_"):
        importances = sorted(
            zip(feature_cols, best_model.feature_importances_),
            key=lambda x: x[1], reverse=True
        )
        print("\nTop feature importances:")
        for feat, imp in importances[:8]:
            print(f"  {feat:16s} {imp:.4f}")

        with open(f"{MODELS_DIR}/feature_importance.json", "w") as f:
            json.dump([{"feature": f_, "importance": float(i)} for f_, i in importances], f, indent=2)

    print(f"\nSaved best model + encoders to '{MODELS_DIR}/'")


if __name__ == "__main__":
    main()
