"""
predict.py
----------
Load the trained model and predict a player's 'overall' rating from
their attributes. Can be used as a library (predict_overall) or run
directly for a demo prediction.

Run:
    python src/predict.py
"""

import joblib
import pandas as pd

from feature_engineering import build_features

MODELS_DIR = "models"


def load_artifacts():
    model = joblib.load(f"{MODELS_DIR}/best_model.joblib")
    encoders = joblib.load(f"{MODELS_DIR}/encoders.joblib")
    feature_cols = joblib.load(f"{MODELS_DIR}/feature_cols.joblib")
    return model, encoders, feature_cols


def predict_overall(player: dict, model=None, encoders=None, feature_cols=None) -> float:
    """
    player: dict with keys age, pace, shooting, passing, dribbling,
            defending, physical, position, preferred_foot
    """
    if model is None:
        model, encoders, feature_cols = load_artifacts()

    df = pd.DataFrame([player])
    X, _, _, _ = build_features(df, encoders=encoders, fit=False)
    X = X[feature_cols]  # ensure same column order as training

    pred = model.predict(X)[0]
    return round(float(pred), 1)


if __name__ == "__main__":
    sample_player = {
        "age": 44,
        "pace": 88,
        "shooting": 12,
        "passing": 75,
        "dribbling": 85,
        "defending": 35,
        "physical": 50,
        "position": "ST",
        "preferred_foot": "Right",
    }

    model, encoders, feature_cols = load_artifacts()
    predicted = predict_overall(sample_player, model, encoders, feature_cols)

    print("Sample player:", sample_player)
    print(f"\nPredicted Overall Rating: {predicted}")
