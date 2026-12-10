# Job Matcher

A small CLI that scrapes LinkedIn job-search results for a keyword and ranks the scraped job **titles**
against that keyword, using BM25, TF-IDF and multilingual sentence embeddings. It does not map titles
to a canonical set and has no evaluation yet (see Limitations and Roadmap).

## What it does
1. `search` scrapes LinkedIn search result pages for one or more keywords (`scraper.py`) and gets back
   titles, companies, locations and links.
2. It indexes the scraped titles of that run as a corpus (`matcher.py`) and ranks them against the
   search keyword by fusing four signals with fixed, hand-set weights (0.25 / 0.15 / 0.30 / 0.30):
   BM25 over compound-aware tokens, TF-IDF cosine, multilingual embedding similarity
   (`paraphrase-multilingual-MiniLM-L12-v2`), and a "domain coherence" score on the words the query and
   title do not share. A coverage factor (share of query words found in the title) scales the lexical scores.
3. Titles above a score threshold are printed and saved as CSV (`search`), or appended to a
   `pipeline.md` checklist plus a `scan-history.tsv` (`pipeline`).

Supporting parts: NPMI collocation detection to find compound phrases such as "working student"
(`collocation.py`), a corpus-vocabulary spell corrector for the query (`corrector.py`), and our own BM25
implementation (`bm25.py`). There is no hand-written synonym dictionary.

## Limitations
- Ranks titles against a keyword you supply; it does not normalise titles to a canonical list.
- No labelled data and no accuracy measurement (no P@1 or MRR). Ranking quality is untested beyond unit tests.
- The spell corrector can rewrite a short query into a different word: with a corpus where "ai" is common,
  "ML Engineer" becomes "ai engineer".
- Weights and thresholds are hand-set.
- Importing the package loads PyTorch and the embedding model, so start-up and tests are slow.
- Scraping LinkedIn can break when the page markup changes and may be against its terms of use; check before use.

## Roadmap (not built)
- A canonical title set with a labelled test set (about 200 titles) and a P@1 / MRR evaluation.
- Lazy imports so tests and `--help` do not load PyTorch.

## Stack
Python, scikit-learn (TF-IDF), sentence-transformers, requests and BeautifulSoup for scraping.

## Install and run
```bash
pip install -r requirements.txt          # or: pip install -e .
python -m job_matcher --help
python -m job_matcher demo               # ranks a built-in list of titles, no scraping
python -m job_matcher search "Working Student AI Engineer" --location Germany
python -m job_matcher pipeline "AI Engineer" --data-dir ./output
```
`search` writes `output/matched_<keyword>.csv` (the folder is created if missing; use `--output` to choose
the file). `pipeline` writes `pipeline.md` and `scan-history.tsv` into `--data-dir` (default `output`).

## Tests
```bash
pytest        # BM25, collocation, correction, utils, CSV output
```

## License
MIT. See [LICENSE](LICENSE).
