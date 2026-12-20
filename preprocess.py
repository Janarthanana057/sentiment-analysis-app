
"""
preprocess.py
Text cleaning and normalization for sentiment analysis.
"""

import re


def clean_text(text: str) -> str:
    """
    Normalize review text while preserving important
    sentiment-related words such as 'not'.
    """

    if not isinstance(text, str):
        return ""

    text = text.lower()

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Expand common contractions
    text = re.sub(r"\bwon't\b", "will not", text)
    text = re.sub(r"\bcan't\b", "cannot", text)
    text = re.sub(r"n't\b", " not", text)

    # Remove punctuation and numbers
    text = re.sub(r"[^a-z\s]", " ", text)

    # Remove extra whitespace
    text = re.sub(r"\s+", " ", text).strip()

    return text


def clean_batch(texts: list[str]) -> list[str]:
    return [clean_text(text) for text in texts]
