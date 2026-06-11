# Job Matcher

A hybrid job-title matcher that maps messy, free-text job titles to a canonical set — combining BM25, TF-IDF, and multilingual sentence embeddings, with **zero hardcoded dictionaries**. Built as a CLI.

## Why
Job titles are noisy ("Sr. ML Eng.", "Werkstudent KI", "AI/ML Engineer (m/w/d)"). Pure keyword matching misses synonyms and cross-language variants. This blends lexical and semantic signals so "KI-Entwickler" and "AI Developer" land on the same canonical title without a maintained synonym list.

## How it works
- **BM25 + TF-IDF** — lexical scoring over tokenized titles (`bm25.py`)
- **Multilingual embeddings** — semantic similarity across German/English (`matcher.py`)
- **Collocation + spell correction** — normalizes noisy input before matching (`collocation.py`, `corrector.py`)
- **Scraper** — pulls candidate titles to match against (`scraper.py`)
- Scores are fused into a single ranked match — no hardcoded dictionary of synonyms.

## Stack
Python · rank-bm25 · scikit-learn (TF-IDF) · sentence-transformers · CLI

## Install & run
```bash
pip install -r requirements.txt          # or: pip install -e .
python -m job_matcher --help
```

## Tests
```bash
pytest        # covers BM25, collocation, correction, utils
```

## License
MIT — see [LICENSE](LICENSE).
