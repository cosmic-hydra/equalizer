"""Grader tests. Determinism and non-inflation are the properties under test."""

import pytest

from equalizer.metrics import (
    accuracy,
    contains_match,
    exact_match,
    majority_vote,
    numeric_match,
    position_buckets,
    unigram_f1,
    vote_accuracy,
)
from equalizer.types import normalise_answer


def test_normalise_takes_the_answer_clause():
    assert normalise_answer("So the total is 72.\nThe answer is 72.") == "72"
    assert normalise_answer("  Answer:  Obleth.  ") == "obleth"


def test_normalise_strips_thousands_separators():
    assert normalise_answer("880,000") == "880000"
    assert normalise_answer("1,234,567") == "1234567"


def test_normalise_does_not_merge_different_answers():
    assert normalise_answer("13") != normalise_answer("14")
    assert normalise_answer("liquid sodium") != normalise_answer("sodium")


def test_exact_match():
    assert exact_match("The answer is 42.", "42")
    assert not exact_match("42.5", "42")


def test_numeric_match_takes_the_last_number():
    assert numeric_match("17 x 3 = 51", "51")
    assert not numeric_match("17 x 3 = 51, so 53", "51")


def test_numeric_match_tolerance():
    assert numeric_match("0.1 + 0.2 = 0.30000000000000004", "0.3")


def test_contains_match_is_token_bounded():
    assert contains_match("The capital is Obleth.", "Obleth")
    # A substring inside a longer token must not count.
    assert not contains_match("parisian food", "paris")
    assert not contains_match("Oblethian", "Obleth")


def test_majority_vote_returns_the_mode():
    winner, votes, distinct = majority_vote(["a", "b", "a"])
    assert (winner, votes, distinct) == ("a", 2, 2)


def test_majority_vote_tie_breaks_to_first_seen():
    # Two-way tie: the earliest candidate wins, and it wins the same way twice.
    first = majority_vote(["b", "a"])[0]
    second = majority_vote(["b", "a"])[0]
    assert first == second == "b"


def test_majority_vote_empty():
    assert majority_vote([]) == ("", 0, 0)


def test_vote_accuracy():
    flags = vote_accuracy([["5", "5", "100"], ["7", "7", "8"]], ["5", "8"])
    assert flags == [True, False]


def test_accuracy():
    assert accuracy([True, False, True, True]) == 0.75
    with pytest.raises(ValueError):
        accuracy([])


def test_unigram_f1():
    assert unigram_f1("liquid sodium", "liquid sodium") == pytest.approx(1.0)
    assert unigram_f1("helium", "liquid sodium") == 0.0
    partial = unigram_f1("liquid metal", "liquid sodium")
    assert 0.0 < partial < 1.0


def test_position_buckets_cover_every_position_exactly_once():
    buckets = position_buckets(10)
    flat = buckets["first"] + buckets["middle"] + buckets["last"]
    assert sorted(flat) == list(range(10))
    assert buckets["first"] == [0, 1, 2]
    assert buckets["last"] == [7, 8, 9]
