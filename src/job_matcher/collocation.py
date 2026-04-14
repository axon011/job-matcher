"""
Collocation Detection & Compound-Aware Tokenizer
=================================================
Mines statistically significant bigram phrases from a corpus using NPMI
(Normalized Pointwise Mutual Information). No hardcoded phrase lists.

NPMI range [-1, 1]:
  -1 = never co-occur
   0 = independent (co-occur by chance)
  +1 = perfect association

Threshold ~0.3-0.5 catches real compounds without noise.
"""

import math
from collections import Counter
from typing import Dict, List, Tuple

from job_matcher.utils import normalize


class CollocationDetector:
    """Discovers compound phrases from corpus statistics."""

    def __init__(self, npmi_threshold: float = 0.35, min_freq: int = 2):
        self.npmi_threshold = npmi_threshold
        self.min_freq = min_freq
        self.collocations: Dict[Tuple[str, str], float] = {}

    def fit(self, documents: List[str]) -> "CollocationDetector":
        unigram_counts: Counter = Counter()
        bigram_counts: Counter = Counter()
        total_tokens = 0
        total_bigrams = 0

        for doc in documents:
            tokens = normalize(doc).split()
            for t in tokens:
                unigram_counts[t] += 1
                total_tokens += 1
            for i in range(len(tokens) - 1):
                bigram_counts[(tokens[i], tokens[i + 1])] += 1
                total_bigrams += 1

        if total_bigrams == 0 or total_tokens == 0:
            return self

        for bigram, count in bigram_counts.items():
            if count < self.min_freq:
                continue

            w1, w2 = bigram
            p_bg = count / total_bigrams
            p_w1 = unigram_counts[w1] / total_tokens
            p_w2 = unigram_counts[w2] / total_tokens

            joint = p_w1 * p_w2
            if joint == 0 or p_bg == 0:
                continue

            pmi = math.log2(p_bg / joint)
            npmi = pmi / (-math.log2(p_bg))

            if npmi >= self.npmi_threshold:
                self.collocations[bigram] = round(npmi, 4)

        self.collocations = dict(
            sorted(self.collocations.items(), key=lambda x: -x[1])
        )
        return self

    def get_phrases(self) -> Dict[Tuple[str, str], float]:
        return self.collocations


class CompoundTokenizer:
    """
    Merges discovered collocations into single tokens.

    Two-pass: bigrams first, then extends to trigrams by checking
    whether adjacent compound+token pairs form another collocation.
    """

    def __init__(self, collocations: Dict[Tuple[str, str], float]):
        self._bigram_set: set = set(collocations.keys())

    def tokenize(self, text: str) -> List[str]:
        tokens = normalize(text).split()

        # Pass 1: merge bigrams
        merged: List[str] = []
        i = 0
        while i < len(tokens):
            if i + 1 < len(tokens) and (tokens[i], tokens[i + 1]) in self._bigram_set:
                merged.append(f"{tokens[i]}_{tokens[i + 1]}")
                i += 2
            else:
                merged.append(tokens[i])
                i += 1

        # Pass 2: extend to trigrams
        if len(merged) < 2:
            return merged

        extended: List[str] = []
        i = 0
        while i < len(merged):
            if i + 1 < len(merged):
                tail = merged[i].rsplit("_", 1)[-1]
                head = merged[i + 1].split("_", 1)[0]
                already_compound = "_" in merged[i] or "_" in merged[i + 1]
                if already_compound and (tail, head) in self._bigram_set:
                    extended.append(f"{merged[i]}_{merged[i + 1]}")
                    i += 2
                    continue
            extended.append(merged[i])
            i += 1

        return extended
