"""Paired inference, multiplicity control and power.

These are the numbers a reviewer checks first, so they are checked here against
arithmetic done in the test rather than against the implementation's output.
"""

import pytest

from equaliser.stats import (
    holm_bonferroni,
    minimum_detectable_effect,
    paired_bootstrap_ci,
    paired_bootstrap_p_value,
    required_n,
    standard_error,
)


def test_paired_ci_is_zero_for_identical_runs():
    a = [1, 0, 1, 1, 0, 1]
    lo, hi = paired_bootstrap_ci(a, a, iterations=500)
    assert lo == hi == 0.0


def test_paired_ci_brackets_the_observed_delta():
    a = [1, 1, 1, 0, 0, 1]
    b = [0, 1, 0, 0, 0, 0]
    delta = sum(x - y for x, y in zip(a, b)) / len(a)  # 3/6 = 0.5
    lo, hi = paired_bootstrap_ci(a, b, iterations=2000)
    assert lo <= delta <= hi
    assert 0.0 <= lo <= hi <= 1.0


def test_paired_ci_narrows_with_a_constant_difference():
    # b is exactly one below a on every item, so the difference never varies.
    a = [1] * 20
    b = [0] * 20
    lo, hi = paired_bootstrap_ci(a, b, iterations=500)
    assert lo == pytest.approx(1.0) and hi == pytest.approx(1.0)


def test_paired_ci_requires_equal_length():
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1, 0], [1])


def test_paired_ci_is_deterministic():
    a = [1, 0, 1, 1, 0, 1, 0, 1]
    b = [0, 0, 1, 0, 0, 1, 0, 0]
    assert paired_bootstrap_ci(a, b, iterations=800, seed=3) == paired_bootstrap_ci(
        a, b, iterations=800, seed=3
    )


def test_paired_p_value_is_one_when_nothing_differs():
    a = [1, 0, 1, 0]
    assert paired_bootstrap_p_value(a, a, iterations=200) == 1.0


def test_paired_p_value_is_small_when_the_gap_is_unanimous():
    a = [1] * 30
    b = [0] * 30
    assert paired_bootstrap_p_value(a, b, iterations=4000) < 0.01


def test_paired_p_value_is_symmetric_in_the_arguments():
    a = [1, 1, 0, 1, 0, 1, 1, 0]
    b = [0, 1, 0, 0, 0, 1, 0, 0]
    assert paired_bootstrap_p_value(a, b, iterations=1500, seed=5) == pytest.approx(
        paired_bootstrap_p_value(b, a, iterations=1500, seed=5)
    )


def test_holm_known_values():
    # m=4: 0.01*4=0.04; 0.03*3=0.09 (monotone max keeps 0.09 for the third);
    # 0.04*2=0.08 -> raised to 0.09 to stay monotone; 0.2*1=0.2.
    assert holm_bonferroni([0.01, 0.04, 0.03, 0.2]) == pytest.approx([0.04, 0.09, 0.09, 0.2])


def test_holm_never_decreases_and_is_never_smaller_than_raw():
    raw = [0.001, 0.02, 0.2, 0.5, 0.9]
    adjusted = holm_bonferroni(raw)
    assert all(adj >= p for adj, p in zip(adjusted, raw))
    assert adjusted == sorted(adjusted)


def test_holm_caps_at_one():
    assert holm_bonferroni([0.5, 0.6, 0.9]) == pytest.approx([1.0, 1.0, 1.0])


def test_holm_empty():
    assert holm_bonferroni([]) == []


def test_holm_rejects_invalid_p_values():
    with pytest.raises(ValueError):
        holm_bonferroni([0.5, 1.5])


def test_mde_matches_the_normal_approximation():
    # (z_{0.975} + z_{0.8}) * sqrt(2 * 0.5 * 0.5 / 30)
    expected = (1.959963984540054 + 0.8416212335729143) * (0.5 / 30) ** 0.5
    assert minimum_detectable_effect(30) == pytest.approx(expected, abs=1e-9)


def test_mde_shrinks_with_more_items():
    small = minimum_detectable_effect(20)
    large = minimum_detectable_effect(2000)
    assert large < small


def test_required_n_inverts_the_mde():
    # If n is chosen for a delta, that delta must be right at the MDE boundary.
    delta = 0.08
    n = required_n(delta)
    assert minimum_detectable_effect(n) <= delta + 1e-9


def test_required_n_rejects_zero_delta():
    with pytest.raises(ValueError):
        required_n(0.0)


def test_standard_error():
    assert standard_error([1.0]) == 0.0
    assert standard_error([2, 4, 4, 4, 5, 5, 7, 9]) == pytest.approx(2.13809 / 8 ** 0.5, abs=1e-5)
