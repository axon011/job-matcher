"""Shared text normalization utilities."""

import re


def normalize(text: str) -> str:
    """Lowercase, strip punctuation except hyphens and slashes."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s/+-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()
