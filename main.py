"""
main.py
FastAPI backend that loads the trained sentiment pipeline and exposes
a /predict endpoint for real-time classification of customer/movie reviews.

Run:  uvicorn main:app --reload --port 8000
Docs: http://127.0.0.1:8000/docs
"""

import joblib
from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from preprocess import clean_text

MODEL_PATH = "sentiment_pipeline.joblib"

app = FastAPI(
    title="Sentiment Analysis API",
    description="Classifies customer/movie reviews as positive or negative.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

# Load once at startup, not per-request, so inference stays fast.
model = joblib.load(MODEL_PATH)


class ReviewRequest(BaseModel):
    review: str


class ReviewResponse(BaseModel):
    review: str
    sentiment: str
    confidence: float


@app.get("/")
def root():
    return {"status": "ok", "message": "Sentiment Analysis API is running"}


@app.post("/predict", response_model=ReviewResponse)
def predict_sentiment(request: ReviewRequest):
    cleaned = clean_text(request.review)
    prediction = model.predict([cleaned])[0]
    probabilities = model.predict_proba([cleaned])[0]
    confidence = max(probabilities)

    return ReviewResponse(
        review=request.review,
        sentiment=prediction,
        confidence=round(float(confidence), 4),
    )
