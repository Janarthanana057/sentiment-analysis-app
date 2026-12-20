
"""
Train and evaluate a TF-IDF + Logistic Regression
sentiment classification pipeline.
"""

from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from preprocess import clean_batch


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "reviews.csv"
MODEL_PATH = BASE_DIR / "sentiment_pipeline.joblib"


def main():

    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    required_columns = {"review", "sentiment"}

    if not required_columns.issubset(df.columns):
        raise ValueError("Dataset must contain review and sentiment columns.")

    df = df.dropna(subset=["review", "sentiment"]).copy()

    if df.empty:
        raise ValueError("Dataset contains no valid reviews.")

    df["clean_review"] = clean_batch(df["review"].astype(str).tolist())

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_review"],
        df["sentiment"],
        test_size=0.25,
        random_state=42,
        stratify=df["sentiment"]
    )

    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                ngram_range=(1, 2),
                min_df=1
            )
        ),
        (
            "clf",
            LogisticRegression(
                max_iter=1000,
                C=5,
                class_weight="balanced"
            )
        )
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)

    print("\nModel Evaluation")
    print("--------------------------")

    print(f"Accuracy: {accuracy_score(y_test, predictions):.2%}")

    print("\nClassification Report:")
    print(classification_report(y_test, predictions, zero_division=0))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    joblib.dump(pipeline, MODEL_PATH)

    print(f"\nModel saved successfully: {MODEL_PATH}")


if __name__ == "__main__":
    main()
