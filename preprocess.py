"""
preprocess.py
Handles cleaning and normalizing raw review text before it goes into the model.
"""

import re
import string


def clean_text(text: str) -> str:
    """
    Lowercases, removes punctuation/numbers/extra whitespace from text.
    Keeps things dependency-light (no external NLTK downloads needed),
    which matters for a real-time API where you want fast, reliable startup.
    """
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)          # remove URLs
    text = re.sub(r"[^a-z\s]", "", text)                 # remove punctuation/numbers
    text = re.sub(r"\s+", " ", text).strip()             # collapse whitespace
    return text


def clean_batch(texts: list[str]) -> list[str]:
    return [clean_text(t) for t in texts]
