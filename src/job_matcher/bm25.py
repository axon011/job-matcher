"""BM25-Okapi implementation for compound-aware tokens."""

import math
from collections import Counter
from typing import Dict, List

import numpy as np


class BM25:
    """
    BM25-Okapi ranking function.

    Operates on pre-tokenized documents (compound-aware tokens),
    so "working_student" is treated as a single term with its own IDF.
    """

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self._doc_tokens: List[List[str]] = []
        self._doc_len: List[int] = []
        self._avgdl: float = 1.0
        self._n_docs: int = 0
        self._idf: Dict[str, float] = {}

    def fit(self, tokenized_docs: List[List[str]]) -> "BM25":
        self._doc_tokens = tokenized_docs
        self._n_docs = len(tokenized_docs)
        self._doc_len = [len(d) for d in tokenized_docs]
        self._avgdl = sum(self._doc_len) / max(self._n_docs, 1)

        df: Counter = Counter()
        for doc in tokenized_docs:
            for term in set(doc):
                df[term] += 1

        for term, freq in df.items():
            self._idf[term] = math.log(
                (self._n_docs - freq + 0.5) / (freq + 0.5) + 1.0
            )
        return self

    def score(self, query_tokens: List[str]) -> np.ndarray:
        scores = np.zeros(self._n_docs)
        for qt in query_tokens:
            idf = self._idf.get(qt)
            if idf is None:
                continue
            for i, doc in enumerate(self._doc_tokens):
                tf = doc.count(qt)
                if tf == 0:
                    continue
                num = tf * (self.k1 + 1)
                den = tf + self.k1 * (
                    1 - self.b + self.b * self._doc_len[i] / self._avgdl
                )
                scores[i] += idf * (num / den)
        return scores
