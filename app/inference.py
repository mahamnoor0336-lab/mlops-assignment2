"""Load a trained model and make single predictions with it."""

import os
from pathlib import Path

import joblib
import pandas as pd

from app.train import FEATURES

DEFAULT_MODEL_PATH = "artifacts/model_A.joblib"


def get_model_path() -> Path:
    """Model location; can be changed with the MODEL_PATH environment variable."""
    return Path(os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))


def load_model(path=None):
    """Return the trained model, or None if the model file does not exist."""
    path = Path(path) if path is not None else get_model_path()
    if not path.exists():
        return None
    return joblib.load(path)


def predict_one(model, x1: float, x2: float) -> dict:
    """Predict the label (0/1) and the probability of label 1 for one input."""
    X = pd.DataFrame([[x1, x2]], columns=FEATURES)
    label = int(model.predict(X)[0])
    probability = float(model.predict_proba(X)[0][1])
    return {"prediction": label, "probability": round(probability, 4)}
