"""
train_model.py
Loads labeled review data, trains a TF-IDF + Logistic Regression sentiment
classifier, evaluates it, and saves the trained pipeline to disk with joblib.

Run:  python app/train_model.py
"""

import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

from preprocess import clean_batch

DATA_PATH = "reviews.csv"
MODEL_PATH = "sentiment_pipeline.joblib"


def main():
    df = pd.read_csv(DATA_PATH)
    df["clean_review"] = clean_batch(df["review"].tolist())

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_review"], df["sentiment"],
        test_size=0.25, random_state=42, stratify=df["sentiment"]
    )

    # Pipeline bundles vectorizer + classifier so the API only needs to
    # load ONE object and call .predict() directly on raw text.
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 1), min_df=1)),
        ("clf", LogisticRegression(max_iter=1000, C=5, class_weight="balanced")),
    ])

    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    acc = accuracy_score(y_test, preds)

    print(f"Test Accuracy: {acc:.2%}\n")
    print("Classification Report:")
    print(classification_report(y_test, preds))

    joblib.dump(pipeline, MODEL_PATH)
    print(f"Model saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
