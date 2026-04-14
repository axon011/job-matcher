"""Tests for text normalization."""

from job_matcher.utils import normalize


class TestNormalize:

    def test_lowercase(self):
        assert normalize("HELLO World") == "hello world"

    def test_strips_punctuation(self):
        assert normalize("(m/w/d)") == "m/w/d"

    def test_preserves_slashes(self):
        assert normalize("m/f/d") == "m/f/d"

    def test_preserves_hyphens(self):
        assert normalize("e-commerce") == "e-commerce"

    def test_preserves_plus(self):
        assert normalize("C++") == "c++"

    def test_collapses_whitespace(self):
        assert normalize("  hello   world  ") == "hello world"

    def test_empty_string(self):
        assert normalize("") == ""
