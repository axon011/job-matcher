"""
Hybrid Job Title Matcher
========================
Five-signal ranker with zero hardcoded dictionaries.

Signals:
  1. BM25 (compound-aware lexical matching)
  2. TF-IDF cosine similarity (corpus-wide term importance)
  3. Multilingual sentence embeddings (semantic matching)
  4. Coverage factor (penalizes partial keyword matches)
  5. Domain coherence (embedding similarity of non-shared words)
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from job_matcher.bm25 import BM25
from job_matcher.collocation import CollocationDetector, CompoundTokenizer
from job_matcher.corrector import QueryCorrector
from job_matcher.utils import normalize


@dataclass
class MatchResult:
    title: str
    bm25: float
    tfidf: float
    embedding: float
    coverage: float
    domain: float
    combined: float


class HybridJobMatcher:
    """
    Five-signal hybrid ranker. No hardcoded lists anywhere.

    Signal 1 -- BM25 (compound-aware):
        Lexical precision. Compound tokens like "working_student"
        get high IDF, making their presence/absence a strong signal.

    Signal 2 -- TF-IDF cosine similarity (compound-aware):
        Corpus-wide term importance with cosine normalization.

    Signal 3 -- Sentence embedding cosine similarity (multilingual):
        Semantic understanding on raw text. Catches acronyms,
        synonyms, and cross-lingual matches.

    Signal 4 -- Coverage factor:
        Fraction of query words found in doc title. Multiplied into
        lexical scores to penalize partial matches.

    Signal 5 -- Domain coherence:
        Embedding similarity between non-shared words of query and
        doc. Isolates role/specialization from job-type signal.
    """

    DEFAULT_MODEL = "paraphrase-multilingual-MiniLM-L12-v2"
    DEFAULT_WEIGHTS = (0.25, 0.15, 0.30, 0.30)

    def __init__(
        self,
        embedding_model: str = DEFAULT_MODEL,
        npmi_threshold: float = 0.35,
        min_phrase_freq: int = 2,
        weights: Tuple[float, float, float, float] = DEFAULT_WEIGHTS,
    ):
        self._w_bm25, self._w_tfidf, self._w_embed, self._w_domain = weights
        self._npmi_threshold = npmi_threshold
        self._min_phrase_freq = min_phrase_freq

        self._corrector = QueryCorrector(max_edit_distance=2)
        self._detector = CollocationDetector(npmi_threshold, min_phrase_freq)
        self._tokenizer: Optional[CompoundTokenizer] = None
        self._bm25: Optional[BM25] = None
        self._tfidf_vec: Optional[TfidfVectorizer] = None
        self._tfidf_matrix = None
        self._embed_model = SentenceTransformer(embedding_model)
        self._doc_embeddings: Optional[np.ndarray] = None
        self._documents: List[str] = []

    # -- indexing ----------------------------------------------------------

    def fit(self, job_titles: List[str]) -> "HybridJobMatcher":
        """Index a corpus of job titles."""
        self._documents = job_titles

        # Spell correction vocabulary
        self._corrector.fit(job_titles)

        # Discover compound phrases via NPMI
        self._detector.fit(job_titles)
        self._tokenizer = CompoundTokenizer(self._detector.get_phrases())

        # Compound-aware tokenization
        tokenized = [self._tokenizer.tokenize(t) for t in job_titles]

        # BM25
        self._bm25 = BM25()
        self._bm25.fit(tokenized)

        # TF-IDF
        self._tfidf_vec = TfidfVectorizer()
        self._tfidf_matrix = self._tfidf_vec.fit_transform(
            [" ".join(toks) for toks in tokenized]
        )

        # Sentence embeddings on raw text
        self._doc_embeddings = self._embed_model.encode(
            job_titles, normalize_embeddings=True, show_progress_bar=False
        )

        return self

    # -- search ------------------------------------------------------------

    def search(self, query: str, top_k: int = 10) -> List[MatchResult]:
        """Search for matching job titles. Returns ranked results."""
        corrected_query, self._last_corrections = self._corrector.correct(query)
        query_tokens = self._tokenizer.tokenize(corrected_query)

        # Signal 1: BM25
        bm25_raw = self._bm25.score(query_tokens)
        bm25_max = bm25_raw.max()
        bm25_norm = bm25_raw / bm25_max if bm25_max > 0 else bm25_raw

        # Signal 2: TF-IDF cosine
        q_tfidf = self._tfidf_vec.transform([" ".join(query_tokens)])
        tfidf_scores = cosine_similarity(q_tfidf, self._tfidf_matrix).flatten()

        # Signal 3: Embedding cosine (max of raw and corrected query)
        q_emb_raw = self._embed_model.encode(
            [query], normalize_embeddings=True, show_progress_bar=False
        )
        q_emb_corrected = self._embed_model.encode(
            [corrected_query], normalize_embeddings=True, show_progress_bar=False
        )
        embed_raw = cosine_similarity(q_emb_raw, self._doc_embeddings).flatten()
        embed_corrected = cosine_similarity(
            q_emb_corrected, self._doc_embeddings
        ).flatten()
        embed_scores = np.maximum(embed_raw, embed_corrected)

        # Signal 4: Coverage
        q_words = set(normalize(corrected_query).split())
        n_docs = len(self._documents)
        coverage_scores = np.zeros(n_docs)
        for i, doc in enumerate(self._documents):
            d_words = set(normalize(doc).split())
            if q_words:
                coverage_scores[i] = len(q_words & d_words) / len(q_words)

        # Signal 5: Domain coherence
        domain_scores = self._compute_domain_coherence(corrected_query, q_words)

        # Fuse: lexical dampened by coverage, semantic independent
        lexical = (
            self._w_bm25 * bm25_norm + self._w_tfidf * tfidf_scores
        ) * coverage_scores

        semantic = self._w_embed * embed_scores + self._w_domain * domain_scores

        combined = lexical + semantic

        top_idx = np.argsort(combined)[::-1][:top_k]
        return [
            MatchResult(
                title=self._documents[i],
                bm25=float(bm25_norm[i]),
                tfidf=float(tfidf_scores[i]),
                embedding=float(embed_scores[i]),
                coverage=float(coverage_scores[i]),
                domain=float(domain_scores[i]),
                combined=float(combined[i]),
            )
            for i in top_idx
        ]

    def _compute_domain_coherence(
        self, query: str, q_words: Set[str]
    ) -> np.ndarray:
        """
        Embedding similarity between non-shared words of query and doc.
        Full overlap on either side scores 1.0.
        """
        n_docs = len(self._documents)
        domain_scores = np.zeros(n_docs)

        doc_remainders: List[str] = []
        q_remainders: List[str] = []
        remainder_indices: List[int] = []

        for i, doc in enumerate(self._documents):
            d_words = set(normalize(doc).split())
            shared = q_words & d_words

            q_rem = " ".join(w for w in normalize(query).split() if w not in shared)
            d_rem = " ".join(w for w in normalize(doc).split() if w not in shared)

            if not q_rem or not d_rem:
                domain_scores[i] = 1.0
            else:
                q_remainders.append(q_rem)
                doc_remainders.append(d_rem)
                remainder_indices.append(i)

        if not remainder_indices:
            return domain_scores

        all_texts = q_remainders + doc_remainders
        all_embs = self._embed_model.encode(
            all_texts, normalize_embeddings=True, show_progress_bar=False
        )

        n = len(remainder_indices)
        q_embs = all_embs[:n]
        d_embs = all_embs[n:]

        for j in range(n):
            sim = float(np.dot(q_embs[j], d_embs[j]))
            domain_scores[remainder_indices[j]] = max(0.0, sim)

        return domain_scores

    # -- diagnostics -------------------------------------------------------

    def explain(self, query: str, top_k: int = 10) -> str:
        """Search with detailed score breakdown."""
        results = self.search(query, top_k)
        corrected_query, corrections = self._corrector.correct(query)
        query_tokens = self._tokenizer.tokenize(corrected_query)
        phrases = list(self._detector.get_phrases().items())[:25]

        lines = [f"Query           : {query}"]
        if corrections:
            lines.append(
                f"Corrected to    : {corrected_query}  "
                f"[{', '.join(f'{o}->{c}' for o, c in corrections)}]"
            )
        lines += [
            f"Compound tokens : {query_tokens}",
            f"Discovered      : {len(phrases)} phrases  (top shown below)",
        ]
        for (w1, w2), score in phrases[:10]:
            lines.append(f"  {w1} {w2}  (NPMI={score})")

        lines += [
            "",
            f"Weights: BM25={self._w_bm25}  TF-IDF={self._w_tfidf}  "
            f"Embed={self._w_embed}  Domain={self._w_domain}",
            "",
            f"{'#':<4} {'Score':>7}  {'BM25':>6} {'TFIDF':>6} "
            f"{'Embed':>6} {'Cov':>5} {'Dom':>5}  Title",
            "-" * 90,
        ]
        for rank, r in enumerate(results, 1):
            lines.append(
                f"{rank:<4} {r.combined:>7.4f}  {r.bm25:>6.4f} {r.tfidf:>6.4f} "
                f"{r.embedding:>6.4f} {r.coverage:>5.2f} {r.domain:>5.2f}  "
                f"{r.title}"
            )
        return "\n".join(lines)

    @property
    def discovered_phrases(self) -> Dict[Tuple[str, str], float]:
        return self._detector.get_phrases()
