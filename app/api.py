"""
api.py
------
FastAPI service that serves the trained model for player overall rating prediction.

Run (from project root):
    uvicorn app.api:app --reload --port 8000

Then open http://127.0.0.1:8000/docs for interactive Swagger UI.
"""

import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from fastapi import FastAPI
from pydantic import BaseModel, Field
from typing import Literal

from predict import load_artifacts, predict_overall

app = FastAPI(
    title="FIFA Player Rating Predictor",
    description="Predicts a football player's Overall rating from their attributes.",
    version="1.0.0",
)

model, encoders, feature_cols = load_artifacts()


class PlayerInput(BaseModel):
    age: int = Field(..., ge=15, le=45, example=24)
    pace: int = Field(..., ge=1, le=99, example=88)
    shooting: int = Field(..., ge=1, le=99, example=82)
    passing: int = Field(..., ge=1, le=99, example=75)
    dribbling: int = Field(..., ge=1, le=99, example=85)
    defending: int = Field(..., ge=1, le=99, example=35)
    physical: int = Field(..., ge=1, le=99, example=70)
    position: Literal["ST", "CF", "LW", "RW", "CAM", "CM", "CDM", "LB", "RB", "CB", "GK"] = "ST"
    preferred_foot: Literal["Left", "Right"] = "Right"


class PredictionResponse(BaseModel):
    predicted_overall: float
    input: PlayerInput


@app.get("/")
def root():
    return {"message": "FIFA Player Rating Predictor API. Visit /docs to try it out."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(player: PlayerInput):
    player_dict = player.dict()
    predicted = predict_overall(player_dict, model, encoders, feature_cols)
    return {"predicted_overall": predicted, "input": player}
