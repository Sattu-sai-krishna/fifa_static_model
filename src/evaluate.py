import joblib
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

from data_loader import load_data
from feature_engineering import build_features

MODELS_DIR = "models"


def main():
    df = load_data()
    model = joblib.load(f"{MODELS_DIR}/best_model.joblib")
    encoders = joblib.load(f"{MODELS_DIR}/encoders.joblib")
    feature_cols = joblib.load(f"{MODELS_DIR}/feature_cols.joblib")

    X, y, _, _ = build_features(df, encoders=encoders, fit=False)
    X = X[feature_cols]

    _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    preds = model.predict(X_test)

    # 1. Actual vs Predicted
    plt.figure(figsize=(6, 6))
    plt.scatter(y_test, preds, alpha=0.4, s=15, color="#2563eb")
    lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    plt.plot(lims, lims, "r--", linewidth=1.5, label="Perfect prediction")
    plt.xlabel("Actual Overall Rating")
    plt.ylabel("Predicted Overall Rating")
    plt.title("Actual vs Predicted Player Overall Rating")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{MODELS_DIR}/actual_vs_predicted.png", dpi=150)
    plt.close()

    # 2. Residuals
    residuals = y_test - preds
    plt.figure(figsize=(6, 4))
    plt.hist(residuals, bins=30, color="#16a34a", alpha=0.8)
    plt.axvline(0, color="red", linestyle="--")
    plt.xlabel("Residual (Actual - Predicted)")
    plt.ylabel("Count")
    plt.title("Residuals Distribution")
    plt.tight_layout()
    plt.savefig(f"{MODELS_DIR}/residuals.png", dpi=150)
    plt.close()

    # 3. Feature importance
    with open(f"{MODELS_DIR}/feature_importance.json") as f:
        importances = json.load(f)[:10]

    feats = [d["feature"] for d in importances][::-1]
    vals = [d["importance"] for d in importances][::-1]

    plt.figure(figsize=(7, 5))
    plt.barh(feats, vals, color="#f97316")
    plt.xlabel("Importance")
    plt.title("Top 10 Feature Importances")
    plt.tight_layout()
    plt.savefig(f"{MODELS_DIR}/feature_importance.png", dpi=150)
    plt.close()

    print("Saved plots to models/: actual_vs_predicted.png, residuals.png, feature_importance.png")


if __name__ == "__main__":
    main()
