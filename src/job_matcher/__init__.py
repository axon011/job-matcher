"""
job_matcher - Hybrid Job Title Matching Engine
===============================================
Zero-hardcoding job title matcher using:
  - NPMI collocation detection (auto-discovers compound phrases)
  - BM25 + TF-IDF (lexical, compound-aware)
  - Multilingual sentence embeddings (semantic)
  - Coverage penalty + domain coherence (precision)
  - Corpus-vocabulary spell correction (typo tolerance)
"""

from job_matcher.matcher import HybridJobMatcher, MatchResult
from job_matcher.scraper import scrape_linkedin

__version__ = "0.1.0"
__all__ = ["HybridJobMatcher", "MatchResult", "scrape_linkedin"]
