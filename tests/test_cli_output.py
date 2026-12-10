"""Tests for CSV output (regression: `search` crashed when output/ did not exist)."""

import csv

from job_matcher.utils import default_csv_name, save_results_csv


def test_save_results_creates_missing_folder(tmp_path):
    target = tmp_path / "output" / "nested" / "matched.csv"
    assert not target.parent.exists()
    save_results_csv([{"Title": "AI Engineer", "Score": 0.9}], str(target), ["Title", "Score"])
    with open(target, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert rows == [{"Title": "AI Engineer", "Score": "0.9"}]


def test_default_csv_name_has_no_path_separators():
    name = default_csv_name("AI/ML Engineer (m/w/d)")
    assert name.startswith("output/matched_")
    assert "/" not in name[len("output/"):]
    assert "\\" not in name
