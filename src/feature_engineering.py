
import pandas as pd
from sklearn.preprocessing import LabelEncoder


NUMERIC_FEATURES = [
    "age", "pace", "shooting", "passing",
    "dribbling", "defending", "physical",
]

CATEGORICAL_FEATURES = ["position", "preferred_foot"]

TARGET = "overall"


def add_derived_features(df):
    df = df.copy()

    # Simple composite skill index - mean of the 6 core attributes
    df["skill_index"] = df[NUMERIC_FEATURES[1:]].mean(axis=1)

    # Attacking vs defensive skew - useful signal for position-agnostic models
    df["attack_score"] = df[["pace", "shooting", "dribbling"]].mean(axis=1)
    df["defense_score"] = df[["defending", "physical"]].mean(axis=1)

    # Age bucket captures the non-linear age/overall relationship
    df["age_bucket"] = pd.cut(
        df["age"], bins=[0, 20, 24, 29, 34, 100],
        labels=["u20", "20-24", "25-29", "30-34", "35+"]
    )

    return df


def build_features(df: pd.DataFrame, encoders: dict | None = None, fit: bool = True):
    """
    Encodes categoricals and returns (X, y, encoders).
    Pass `encoders` (from training) when transforming new/inference data so
    categories map to the same integer codes.
    """
    df = add_derived_features(df)

    if encoders is None:
        encoders = {}

    cat_cols = CATEGORICAL_FEATURES + ["age_bucket"]

    for col in cat_cols:
        if fit:
            le = LabelEncoder()
            df[col + "_enc"] = le.fit_transform(df[col].astype(str))
            encoders[col] = le
        else:
            le = encoders[col]
            # handle unseen categories gracefully at inference time
            df[col + "_enc"] = df[col].astype(str).map(
                lambda v: le.transform([v])[0] if v in le.classes_ else -1
            )

    feature_cols = NUMERIC_FEATURES + ["skill_index", "attack_score", "defense_score"] + \
        [c + "_enc" for c in cat_cols]

    X = df[feature_cols]
    y = df[TARGET] if TARGET in df.columns else None

    return X, y, encoders, feature_cols
