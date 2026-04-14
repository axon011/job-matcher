"""Tests for QueryCorrector and Damerau-Levenshtein distance."""

from job_matcher.corrector import QueryCorrector, damerau_levenshtein


class TestDamerauLevenshtein:

    def test_identical(self):
        assert damerau_levenshtein("hello", "hello") == 0

    def test_transposition(self):
        # "studnet" -> "student" is a single transposition
        assert damerau_levenshtein("studnet", "student") == 1

    def test_insertion(self):
        assert damerau_levenshtein("enginee", "engineer") == 1

    def test_deletion(self):
        assert damerau_levenshtein("engineer", "enginee") == 1

    def test_substitution(self):
        assert damerau_levenshtein("cat", "car") == 1

    def test_multiple_edits(self):
        assert damerau_levenshtein("kitten", "sitting") == 3

    def test_empty_strings(self):
        assert damerau_levenshtein("", "") == 0
        assert damerau_levenshtein("abc", "") == 3
        assert damerau_levenshtein("", "abc") == 3


class TestQueryCorrector:

    def setup_method(self):
        self.corrector = QueryCorrector(max_edit_distance=2, min_freq_for_dist2=2)
        corpus = [
            "Working Student AI Engineer",
            "Working Student Machine Learning Engineer",
            "Working Student Data Science",
            "Software Engineer",
            "Senior Software Engineer",
            "Data Scientist",
        ]
        self.corrector.fit(corpus)

    def test_no_correction_needed(self):
        result, corrections = self.corrector.correct("working student")
        assert result == "working student"
        assert corrections == []

    def test_transposition_correction(self):
        result, corrections = self.corrector.correct("working studnet")
        assert result == "working student"
        assert ("studnet", "student") in corrections

    def test_unknown_word_kept(self):
        # "xyzzyplugh" is too far from any vocab word
        result, corrections = self.corrector.correct("xyzzyplugh")
        assert result == "xyzzyplugh"
        assert corrections == []

    def test_dist2_requires_frequency(self):
        # A word that's distance-2 from a rare vocab word should not be corrected
        corrector = QueryCorrector(max_edit_distance=2, min_freq_for_dist2=10)
        corrector.fit(["engines"])  # "engines" appears once, threshold is 10
        result, corrections = corrector.correct("engineer")
        assert result == "engineer"  # should NOT be corrected to "engines"

    def test_prefers_higher_frequency(self):
        corrector = QueryCorrector(max_edit_distance=1)
        # "engineer" appears 4 times, "engines" appears 1 time
        corpus = [
            "AI Engineer",
            "Software Engineer",
            "Data Engineer",
            "ML Engineer",
            "BU Engines",
        ]
        corrector.fit(corpus)
        # "engineex" -> "engineer" is distance 1 (delete 'x')
        # "engineex" -> "engines" is distance 3 (too far)
        # So it should correct to "engineer" (the frequent, close match)
        result, corrections = corrector.correct("engineex")
        assert result == "engineer"
        assert ("engineex", "engineer") in corrections
