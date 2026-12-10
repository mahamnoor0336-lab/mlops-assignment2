"""REST API that serves the trained model with FastAPI.

Start locally with:
    uvicorn app.api:app --reload
Interactive documentation: http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from app.inference import get_model_path, load_model, predict_one


class PredictRequest(BaseModel):
    x1: float
    x2: float


class PredictResponse(BaseModel):
    prediction: int
    probability: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once when the API starts, not on every request.
    app.state.model = load_model()
    yield


app = FastAPI(title="ML Model API", version="1.0", lifespan=lifespan)


@app.get("/health")
def health():
    model_loaded = getattr(app.state, "model", None) is not None
    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "model_path": str(get_model_path()),
    }


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    model = getattr(app.state, "model", None)
    if model is None:
        raise HTTPException(status_code=503, detail="Model not available. Train the model first.")
    return predict_one(model, request.x1, request.x2)
