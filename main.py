
"""
main.py
FastAPI backend for sentiment analysis.
"""

from pathlib import Path

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from preprocess import clean_text


BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "sentiment_pipeline.joblib"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}. "
        "Run train_model.py first."
    )

model = joblib.load(MODEL_PATH)

app = FastAPI(
    title="Sentiment Analysis API",
    description="Classifies customer and movie reviews as positive or negative.",
    version="1.1.0",
)

# Replace this with your actual frontend origin before deployment.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)


class ReviewRequest(BaseModel):
    review: str = Field(
        ...,
        min_length=1,
        max_length=10000,
        description="Review text to analyze"
    )


class ReviewResponse(BaseModel):
    review: str
    sentiment: str
    confidence: float


@app.get("/")
def root():
    return {
        "status": "ok",
        "message": "Sentiment Analysis API is running"
    }


@app.post("/predict", response_model=ReviewResponse)
def predict_sentiment(request: ReviewRequest):

    cleaned = clean_text(request.review)

    if not cleaned:
        raise HTTPException(
            status_code=422,
            detail="Review must contain meaningful text."
        )

    try:
        prediction = model.predict([cleaned])[0]
        probabilities = model.predict_proba([cleaned])[0]
        confidence = max(probabilities)

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Unable to process sentiment prediction."
        )

    return ReviewResponse(
        review=request.review,
        sentiment=str(prediction),
        confidence=round(float(confidence), 4),
    )
