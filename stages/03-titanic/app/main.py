from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

MODEL_VERSION = "v3.0"
VARIANT = "titanic-fare-regression"
artifact = joblib.load(Path(__file__).with_name("model.pkl"))
app = FastAPI(title="Titanic Fare Inference API", version=MODEL_VERSION)


class Passenger(BaseModel):
    Pclass: int = Field(ge=1, le=3)
    Sex: Literal["male", "female"]
    Age: float | None = Field(default=None, ge=0, le=120)
    SibSp: int = Field(ge=0)
    Parch: int = Field(ge=0)


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict")
def predict(passenger: Passenger) -> dict:
    features = pd.DataFrame([passenger.model_dump()])
    features["Age"] = features["Age"].fillna(artifact["age_median"])
    features = pd.get_dummies(features, columns=["Sex"], dtype=int).reindex(
        columns=artifact["columns"], fill_value=0
    )
    estimate = float(artifact["model"].predict(features)[0])
    return {
        "model_version": MODEL_VERSION,
        "variant": VARIANT,
        "fare_estimate": round(max(0.0, estimate), 2),
    }
