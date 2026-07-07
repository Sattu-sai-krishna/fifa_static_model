# FIFA Player Rating Predictor ⚽

Predicts a football player's **Overall rating** from their in-game attributes
(pace, shooting, passing, dribbling, defending, physical, age, position) using
machine learning. Trained and served end-to-end: data → features → model → API.

## Problem Statement
Given a player's attributes, predict their FIFA-style Overall rating (0-99).
This is a **regression** problem, benchmarked across Linear Regression, Random
Forest, and XGBoost.

## Dataset
This project ships with `src/generate_data.py`, which generates a realistic
synthetic dataset (5,000 players) with the exact schema of the popular Kaggle
"FIFA player dataset" — same columns, realistic position-based attribute
distributions, and an age curve (peak performance ~25-29).

**To use a real dataset instead:** download any FIFA/FC player CSV from
Kaggle, drop it in `data/raw/`, update `DATA_PATH` and `COLUMN_RENAME_MAP` in
`src/data_loader.py` to match its column names — no other code changes needed.

## Project Structure
```
fifa-player-rating-prediction/
├── data/
│   ├── raw/                  # raw CSV (generated or downloaded)
│   └── processed/
├── models/                   # saved model, encoders, metrics, plots
├── src/
│   ├── generate_data.py      # synthetic dataset generator
│   ├── data_loader.py        # loads + cleans data
│   ├── feature_engineering.py# encodes categoricals, derived features
│   ├── train.py              # trains & compares models, saves best
│   ├── predict.py            # loads model, predicts for new players
│   └── evaluate.py           # generates evaluation plots
├── app/
│   └── api.py                # FastAPI service for live predictions
├── notebooks/
│   └── eda.ipynb             # exploratory data analysis
├── requirements.txt
└── README.md
```

## Setup
```bash
pip install -r requirements.txt
```

## Run the Full Pipeline
```bash
# 1. Generate the dataset (skip if using your own CSV)
python src/generate_data.py

# 2. Train models (Linear Regression, Random Forest, XGBoost) and save the best
python src/train.py

# 3. Generate evaluation plots
python src/evaluate.py

# 4. Try a sample prediction from the command line
python src/predict.py

# 5. Serve as a REST API
uvicorn app.api:app --reload --port 8000
# then open http://127.0.0.1:8000/docs
```

## Results (on synthetic dataset, 5,000 players)
| Model             | MAE  | RMSE | R²     |
|-------------------|------|------|--------|
| Linear Regression | 3.30 | 4.13 | 0.628  |
| Random Forest      | **2.04** | **2.58** | **0.854** |
| XGBoost           | 2.08 | 2.61 | 0.851  |

Random Forest was selected as the best model based on lowest RMSE.

**Top predictive features:** overall skill index (avg of core attributes),
attack score, defense score, and physical — matching real football intuition
(a player's rounded skill level dominates, position-specific strengths matter
more at the margins).

## API Example
```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "age": 24, "pace": 88, "shooting": 82, "passing": 75,
    "dribbling": 85, "defending": 35, "physical": 70,
    "position": "ST", "preferred_foot": "Right"
  }'
```
Response:
```json
{"predicted_overall": 79.0, "input": {...}}
```

## Possible Extensions
- Swap in a real Kaggle FIFA/FC dataset for authentic player data
- Predict **market value** or **wage** instead of/alongside overall rating
- Add SHAP explainability for per-prediction feature contribution
- Deploy the FastAPI backend to Render and build a simple frontend (form → prediction)
- Extend to **match-level** prediction (team stats → match outcome) as a v2

## Tech Stack
Python, pandas, scikit-learn, XGBoost, FastAPI, matplotlib
