"""Tests for BM25 ranking."""

import numpy as np

from job_matcher.bm25 import BM25


class TestBM25:

    def setup_method(self):
        self.docs = [
            ["working_student", "ai", "engineer"],
            ["ai", "engineer"],
            ["working_student", "data", "science"],
            ["senior", "software", "engineer"],
        ]
        self.bm25 = BM25()
        self.bm25.fit(self.docs)

    def test_exact_match_scores_highest(self):
        scores = self.bm25.score(["working_student", "ai", "engineer"])
        assert np.argmax(scores) == 0  # doc 0 is exact match

    def test_partial_match_scores_lower(self):
        scores = self.bm25.score(["working_student", "ai", "engineer"])
        assert scores[0] > scores[1]  # full match > partial match

    def test_no_match_scores_zero(self):
        scores = self.bm25.score(["xyz", "abc"])
        assert all(s == 0 for s in scores)

    def test_empty_query(self):
        scores = self.bm25.score([])
        assert all(s == 0 for s in scores)

    def test_idf_weights_rare_terms_higher(self):
        # "working_student" appears in 2/4 docs, "senior" in 1/4
        # "senior" should have higher IDF
        assert self.bm25._idf["senior"] > self.bm25._idf["engineer"]

    def test_compound_token_treated_as_single_term(self):
        # "working_student" is one token — docs without it get no score for it
        scores = self.bm25.score(["working_student"])
        assert scores[0] > 0   # doc 0 has it
        assert scores[1] == 0  # doc 1 doesn't
        assert scores[2] > 0   # doc 2 has it
        assert scores[3] == 0  # doc 3 doesn't
