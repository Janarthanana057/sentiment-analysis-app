# Sentiment Analysis App (Customer / Movie Reviews)

A small end-to-end project: train an NLP sentiment classifier, then serve it
through a FastAPI backend for real-time predictions.

## File structure

```
sentiment-analysis-app/
├── data/
│   └── reviews.csv          # labeled training data (review, sentiment)
├── model/
│   └── sentiment_pipeline.joblib   # trained model (created after training)
├── app/
│   ├── preprocess.py         # text cleaning functions
│   ├── train_model.py        # trains + evaluates + saves the model
│   └── main.py                # FastAPI app exposing /predict
├── requirements.txt
└── README.md
```

## How it works

1. **preprocess.py** — lowercases text, strips URLs/punctuation/numbers.
2. **train_model.py** — reads `data/reviews.csv`, splits train/test,
   builds a `TfidfVectorizer -> LogisticRegression` pipeline, prints
   accuracy + classification report, saves the pipeline as one `.joblib` file.
3. **main.py** — loads that single joblib file once at startup and exposes
   a `POST /predict` endpoint that returns sentiment + confidence for any
   input review.

## Setup

```bash
cd sentiment-analysis-app
python -m venv venv
source venv/bin/activate        # venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Train the model

```bash
cd app
python train_model.py
```

Sample output:
```
Test Accuracy: 100.00%

Classification Report:
              precision    recall  f1-score   support
    negative       1.00      1.00      1.00        38
    positive       1.00      1.00      1.00        37
    accuracy                           1.00        75

Model saved to ../model/sentiment_pipeline.joblib
```
> Note: 100% here is because the demo dataset is small/templated and easy
> to separate. Swap in a real dataset (e.g. IMDB 50k reviews, or Amazon
> product reviews from Kaggle) for a realistic score — expect ~85-90%
> accuracy with this same pipeline on real-world data.

## Run the API

```bash
uvicorn main:app --reload --port 8000
```

Open http://127.0.0.1:8000/docs for interactive Swagger UI.

### Example request

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"review": "The delivery was fast and the product quality is amazing!"}'
```

### Example response

```json
{
  "review": "The delivery was fast and the product quality is amazing!",
  "sentiment": "positive",
  "confidence": 0.847
}
```

## Resume bullet points these support

- Sentiment analysis app using Python + NLP + ML (TF-IDF + Logistic Regression).
- FastAPI backend exposing a `/predict` endpoint for real-time classification.
- Preprocessing pipeline + trained model saved as a single reusable artifact.

## Next steps to level this up for your internship

- Swap the demo CSV for a real dataset (IMDB, Amazon Reviews, Yelp).
- Try a stronger model: `SVM`, `RandomForest`, or a fine-tuned `DistilBERT`
  (via HuggingFace `transformers`) for higher accuracy.
- Add a `/predict/batch` endpoint that accepts a list of reviews.
- Add basic logging + a `/health` endpoint for production readiness.
- Write unit tests with `pytest` for `preprocess.py` and the API routes.
