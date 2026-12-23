"""Statistics tests.

The pass@k test is the important one: it compares the product form used in
production against the exact combinatorial definition, so a sign error or an
off-by-one in the loop cannot pass unnoticed.
"""

import math

import pytest

from equalizer.stats import (
    bootstrap_ci,
    mcnemar_exact,
    mean,
    pass_at_k,
    pass_at_k_exact,
    stdev,
    summarise,
    wilson_interval,
)


@pytest.mark.parametrize(
    "n,k",
    [
        (1, 1),
        (2, 1), (2, 2),
        (5, 1), (5, 2), (5, 3), (5, 5),
        (10, 1), (10, 2), (10, 3), (10, 5), (10, 10),
        (20, 1), (20, 5), (20, 10),
        (50, 1), (50, 10), (50, 50),
    ],
)
def test_pass_at_k_matches_exact_definition(n, k):
    for c in range(0, n + 1):
        assert pass_at_k(n, c, k) == pytest.approx(pass_at_k_exact(n, c, k), rel=0, abs=1e-12)


def test_pass_at_k_boundaries():
    assert pass_at_k(10, 0, 1) == 0.0
    assert pass_at_k(10, 10, 1) == 1.0
    # n - c < k means at least k correct samples exist => certainty.
    assert pass_at_k(10, 9, 5) == 1.0
    assert pass_at_k(10, 0, 10) == 0.0


def test_pass_at_k_known_value():
    # n=10, c=2, k=5: 1 - (4/9)(1/2) = 7/9
    assert pass_at_k(10, 2, 5) == pytest.approx(7 / 9, abs=1e-12)


def test_pass_at_k_monotone_in_k():
    values = [pass_at_k(10, 3, k) for k in range(1, 11)]
    assert all(b >= a for a, b in zip(values, values[1:]))


def test_pass_at_k_rejects_bad_arguments():
    with pytest.raises(ValueError):
        pass_at_k(10, 2, 11)
    with pytest.raises(ValueError):
        pass_at_k(10, 11, 1)
    with pytest.raises(ValueError):
        pass_at_k(0, 0, 1)


def test_wilson_interval_brackets_the_estimate():
    lo, hi = wilson_interval(7, 10)
    assert lo < 0.7 < hi
    assert 0.0 <= lo <= hi <= 1.0


def test_wilson_interval_edges():
    lo, hi = wilson_interval(0, 10)
    assert lo == 0.0 and 0.0 < hi < 0.4
    lo, hi = wilson_interval(10, 10)
    assert hi == 1.0 and 0.6 < lo < 1.0


def test_wilson_interval_known_value():
    # Standard reference: 7/8 at 95% is [0.5291, 0.9776].
    lo, hi = wilson_interval(7, 8)
    assert lo == pytest.approx(0.5291, abs=1e-4)
    assert hi == pytest.approx(0.9776, abs=1e-4)


def test_bootstrap_is_deterministic_and_ordered():
    values = [1, 0, 1, 1, 0, 1, 1, 1, 0, 1]
    a = bootstrap_ci(values, iterations=2000, seed=7)
    b = bootstrap_ci(values, iterations=2000, seed=7)
    assert a == b
    assert a[0] <= mean(values) <= a[1]


def test_bootstrap_seed_is_actually_used():
    # Continuous values, so the interpolated quantiles are not quantised onto the
    # same handful of sums the way a 0/1 vector would be.
    values = [i / 37.0 for i in range(20)]
    assert bootstrap_ci(values, iterations=500, seed=1) != bootstrap_ci(values, iterations=500, seed=2)


def test_bootstrap_degenerate_input():
    lo, hi = bootstrap_ci([1.0, 1.0, 1.0], iterations=200)
    assert lo == hi == 1.0


def test_mcnemar_known_values():
    # 6 discordant pairs all in one direction: 2 * (1/2)^6 = 1/32
    assert mcnemar_exact(6, 0) == pytest.approx(0.03125)
    # No discordant pairs: no evidence of a difference.
    assert mcnemar_exact(0, 0) == 1.0
    # Symmetric: swapping b and c cannot change the p-value.
    assert mcnemar_exact(3, 1) == pytest.approx(mcnemar_exact(1, 3))


def test_mcnemar_is_capped_at_one():
    assert mcnemar_exact(2, 2) == 1.0


def test_stdev_and_mean():
    assert mean([1, 2, 3]) == 2
    assert stdev([1]) == 0.0
    assert stdev([2, 4, 4, 4, 5, 5, 7, 9]) == pytest.approx(2.13809, abs=1e-5)


def test_summarise_shape():
    s = summarise([1, 1, 0, 1], iterations=200)
    assert s["n"] == 4
    assert s["mean"] == 0.75
    assert s["ci_low"] <= s["mean"] <= s["ci_high"]
    assert s["ci_level"] == 0.95
