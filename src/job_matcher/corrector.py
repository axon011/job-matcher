"""
Corpus-Vocabulary Spell Correction
===================================
No external word lists. Vocabulary is built from job titles during fit().
Uses Damerau-Levenshtein distance (handles transpositions as single edits).

Distance-2 corrections require the candidate to appear frequently in the
corpus, preventing rare words from overriding common ones absent from a
small corpus.
"""

from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

from job_matcher.utils import normalize


class QueryCorrector:

    def __init__(self, max_edit_distance: int = 2, min_freq_for_dist2: int = 3):
        self.max_edit_distance = max_edit_distance
        self._min_freq_for_dist2 = min_freq_for_dist2
        self._vocab: Set[str] = set()
        self._vocab_freq: Counter = Counter()
        self._vocab_by_len: Dict[int, List[str]] = {}

    def fit(self, documents: List[str]) -> "QueryCorrector":
        """Build vocabulary with frequency counts from corpus."""
        self._vocab_freq = Counter()
        for doc in documents:
            for token in normalize(doc).split():
                self._vocab_freq[token] += 1
        self._vocab = set(self._vocab_freq.keys())

        self._vocab_by_len = {}
        for word in self._vocab:
            wlen = len(word)
            for L in range(
                max(1, wlen - self.max_edit_distance),
                wlen + self.max_edit_distance + 1,
            ):
                self._vocab_by_len.setdefault(L, []).append(word)

        return self

    def correct(self, query: str) -> Tuple[str, List[Tuple[str, str]]]:
        """
        Correct query tokens against corpus vocabulary.

        Returns:
            (corrected_query, list of (original, corrected) pairs)
        """
        tokens = normalize(query).split()
        corrections: List[Tuple[str, str]] = []
        corrected: List[str] = []

        for token in tokens:
            if token in self._vocab:
                corrected.append(token)
            else:
                best = self._find_closest(token)
                if best is not None:
                    corrections.append((token, best))
                    corrected.append(best)
                else:
                    corrected.append(token)

        return " ".join(corrected), corrections

    def _find_closest(self, word: str) -> Optional[str]:
        """Find closest vocab word. Prefers lower distance, then higher frequency."""
        candidates = set()
        wlen = len(word)
        for L in range(
            max(1, wlen - self.max_edit_distance),
            wlen + self.max_edit_distance + 1,
        ):
            candidates.update(self._vocab_by_len.get(L, []))

        best_word = None
        best_dist = self.max_edit_distance + 1
        best_freq = 0

        for candidate in candidates:
            dist = damerau_levenshtein(word, candidate)
            if dist > self.max_edit_distance:
                continue

            freq = self._vocab_freq.get(candidate, 0)

            if dist == 2 and freq < self._min_freq_for_dist2:
                continue

            if dist < best_dist or (dist == best_dist and freq > best_freq):
                best_dist = dist
                best_word = candidate
                best_freq = freq

        return best_word


def damerau_levenshtein(s1: str, s2: str) -> int:
    """Optimal string alignment distance (restricted Damerau-Levenshtein)."""
    len1, len2 = len(s1), len(s2)
    if abs(len1 - len2) > 2:
        return abs(len1 - len2)

    d = [[0] * (len2 + 1) for _ in range(len1 + 1)]

    for i in range(len1 + 1):
        d[i][0] = i
    for j in range(len2 + 1):
        d[0][j] = j

    for i in range(1, len1 + 1):
        for j in range(1, len2 + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            d[i][j] = min(
                d[i - 1][j] + 1,
                d[i][j - 1] + 1,
                d[i - 1][j - 1] + cost,
            )
            if (
                i > 1
                and j > 1
                and s1[i - 1] == s2[j - 2]
                and s1[i - 2] == s2[j - 1]
            ):
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)

    return d[len1][len2]
