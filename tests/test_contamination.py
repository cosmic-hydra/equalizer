"""Contamination probing."""

import pytest

from equaliser.contamination import contamination_scan, ngram_set, overlap_fraction

REF = "the quick brown fox jumps over the lazy dog and then runs away again"


def test_ngram_set():
    assert ngram_set("a b c d", 2) == {("a", "b"), ("b", "c"), ("c", "d")}


def test_ngram_set_too_short_is_empty():
    assert ngram_set("a b", 5) == set()


def test_ngram_set_is_case_and_punctuation_insensitive():
    assert ngram_set("The QUICK, brown", 2) == ngram_set("the quick brown", 2)


def test_overlap_fraction_identical_text_is_one():
    text = "the quick brown fox jumps"
    assert overlap_fraction(text, ngram_set(REF, 3), 3) == pytest.approx(1.0)


def test_overlap_fraction_unrelated_text_is_zero():
    assert overlap_fraction("quantum chromodynamics lattice gauge", ngram_set(REF, 3), 3) == 0.0


def test_scan_flags_verbatim_and_clears_the_rest():
    result = contamination_scan(
        [("leak", "the quick brown fox jumps over the lazy dog"),
         ("clean", "astronomy is the study of celestial objects")],
        REF,
        n=3,
    )
    statuses = {row["example_id"]: row["status"] for row in result["rows"]}
    assert statuses == {"leak": "flagged", "clean": "clear"}
    assert result["flagged"] == 1
    assert result["contamination_rate"] == pytest.approx(0.5)


def test_short_items_are_undecidable_not_clean():
    # An item shorter than n yields no n-grams. Calling that "clear" would be
    # reporting an absence of evidence as evidence of absence.
    result = contamination_scan([("tiny", "yes")], REF, n=13)
    assert result["rows"][0]["status"] == "undecidable"
    assert result["undecidable"] == 1
    assert result["contamination_rate"] == 0.0


def test_threshold_is_respected():
    text = "the quick brown fox jumps over the lazy dog"
    strict = contamination_scan([("x", text)], REF, n=3, threshold=1.0)
    loose = contamination_scan([("x", text)], REF, n=3, threshold=0.01)
    assert loose["flagged"] == 1


def test_scan_reports_its_own_limit():
    result = contamination_scan([("x", "a b c")], REF, n=2)
    assert "verbatim" in result["caveat"]


def test_validation():
    with pytest.raises(ValueError):
        contamination_scan([("x", "a")], REF, n=0)
    with pytest.raises(ValueError):
        contamination_scan([("x", "a")], REF, n=2, threshold=0.0)
