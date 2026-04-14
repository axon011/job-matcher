"""Tests for CollocationDetector and CompoundTokenizer."""

from job_matcher.collocation import CollocationDetector, CompoundTokenizer


class TestCollocationDetector:

    def test_discovers_frequent_bigrams(self):
        corpus = [
            "working student ai",
            "working student ml",
            "working student data",
            "senior ai engineer",
            "senior ml engineer",
        ]
        detector = CollocationDetector(npmi_threshold=0.3, min_freq=2)
        detector.fit(corpus)
        phrases = detector.get_phrases()

        # "working student" appears 3 times — should be discovered
        assert ("working", "student") in phrases

    def test_ignores_rare_bigrams(self):
        corpus = [
            "working student ai",
            "senior ai engineer",
            "senior ml engineer",
            "data scientist lead",
        ]
        detector = CollocationDetector(npmi_threshold=0.3, min_freq=3)
        detector.fit(corpus)
        phrases = detector.get_phrases()

        # Nothing appears 3+ times
        assert len(phrases) == 0

    def test_empty_corpus(self):
        detector = CollocationDetector()
        detector.fit([])
        assert detector.get_phrases() == {}

    def test_single_word_docs(self):
        detector = CollocationDetector()
        detector.fit(["hello", "world", "test"])
        assert detector.get_phrases() == {}


class TestCompoundTokenizer:

    def test_merges_known_bigrams(self):
        collocations = {("working", "student"): 1.0}
        tokenizer = CompoundTokenizer(collocations)
        tokens = tokenizer.tokenize("Working Student AI Engineer")
        assert tokens == ["working_student", "ai", "engineer"]

    def test_no_merge_for_unknown(self):
        collocations = {("working", "student"): 1.0}
        tokenizer = CompoundTokenizer(collocations)
        tokens = tokenizer.tokenize("Senior AI Engineer")
        assert tokens == ["senior", "ai", "engineer"]

    def test_trigram_merge(self):
        collocations = {
            ("site", "reliability"): 1.0,
            ("reliability", "engineer"): 0.8,
        }
        tokenizer = CompoundTokenizer(collocations)
        tokens = tokenizer.tokenize("Site Reliability Engineer")
        assert tokens == ["site_reliability_engineer"]

    def test_empty_input(self):
        tokenizer = CompoundTokenizer({})
        assert tokenizer.tokenize("") == []

    def test_single_word(self):
        tokenizer = CompoundTokenizer({("a", "b"): 1.0})
        assert tokenizer.tokenize("hello") == ["hello"]
