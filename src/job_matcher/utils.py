"""Shared text normalization utilities."""

import csv
import re
from pathlib import Path
from typing import Dict, List, Sequence


def normalize(text: str) -> str:
    """Lowercase, strip punctuation except hyphens and slashes."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s/+-]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def default_csv_name(keyword: str) -> str:
    """Output path for a keyword, safe for file systems ("AI/ML Eng" has a slash)."""
    safe = re.sub(r"[^\w-]+", "_", keyword.strip())[:25] or "results"
    return f"output/matched_{safe}.csv"


def save_results_csv(rows: List[Dict], path: str, fieldnames: Sequence[str]) -> None:
    """Write rows to a CSV file, creating the parent folder first."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(fieldnames))
        writer.writeheader()
        writer.writerows(rows)
