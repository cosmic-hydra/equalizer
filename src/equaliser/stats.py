"""Statistics used by every reported number.

Nothing here is decorative. Each function is the exact estimator a paper
defines, or a standard interval, and each is unit-tested against an
independent brute-force computation in ``tests/test_stats.py``.
"""

from __future__ import annotations

import math
import random
from typing import Iterable, List, Sequence, Tuple

Z_95 = 1.959963984540054


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean of empty sequence")
    return sum(values) / len(values)


def stdev(values: Sequence[float]) -> float:
    """Sample standard deviation (n-1 denominator). Zero for n < 2."""
    n = len(values)
    if n < 2:
        return 0.0
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1))


def wilson_interval(successes: int, n: int, z: float = Z_95) -> Tuple[float, float]:
    """Wilson score interval for a binomial proportion.

    Preferred over the normal approximation because accuracy on a 20-item
    fixture sits near the boundary where the normal interval misbehaves.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if successes < 0 or successes > n:
        raise ValueError("successes must be in [0, n]")
    if successes == 0:
        # Exact endpoint: the bound is 0, not a floating-point near-zero.
        return (0.0, _wilson_upper(0, n, z))
    if successes == n:
        return (_wilson_lower(n, n, z), 1.0)
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def _wilson_lower(successes: int, n: int, z: float) -> float:
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))) / denom
    return max(0.0, centre - half)


def _wilson_upper(successes: int, n: int, z: float) -> float:
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))) / denom
    return min(1.0, centre + half)


def _quantile(sorted_values: Sequence[float], q: float) -> float:
    """Linear-interpolated quantile on an already sorted sequence (R type 7)."""
    if not sorted_values:
        raise ValueError("empty sequence")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = q * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * (pos - lo)


def bootstrap_ci(
    values: Sequence[float],
    level: float = 0.95,
    iterations: int = 10_000,
    seed: int = 0,
) -> Tuple[float, float]:
    """Percentile bootstrap interval for the mean.

    Seeded: two runs of the harness on the same scores give the same interval,
    which is a precondition for a report anyone can check.
    """
    if not values:
        raise ValueError("bootstrap of empty sequence")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    if iterations < 1:
        raise ValueError("iterations must be >= 1")
    rng = random.Random(seed)
    n = len(values)
    stats = []
    for _ in range(iterations):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        stats.append(sum(sample) / n)
    stats.sort()
    alpha = (1.0 - level) / 2.0
    return (_quantile(stats, alpha), _quantile(stats, 1.0 - alpha))


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator (Chen et al., 2021, Eq. 1).

    ``n`` samples per problem, ``c`` of them correct. The product form is used
    instead of ``1 - C(n-c,k)/C(n,k)`` because the binomials overflow for
    realistic n and the product does not.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= c <= n:
        raise ValueError("c must be in [0, n]")
    if k <= 0:
        raise ValueError("k must be positive")
    if k > n:
        raise ValueError("k must be <= n")
    if n - c < k:
        return 1.0
    prod = 1.0
    for i in range(n - c + 1, n + 1):
        prod *= 1.0 - k / i
    return 1.0 - prod


def pass_at_k_exact(n: int, c: int, k: int) -> float:
    """The combinatorial definition, for tests only. O(1) big-int arithmetic."""
    if n <= 0 or k <= 0 or k > n or not 0 <= c <= n:
        raise ValueError("invalid arguments")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def mcnemar_exact(b: int, c: int) -> float:
    """Exact McNemar test p-value for paired correctness vectors.

    ``b`` and ``c`` are the discordant counts: A-right/B-wrong and
    A-wrong/B-right. Two-proportion comparison on unpaired scores overstates
    significance; this is the paired test a reviewer expects.
    """
    if b < 0 or c < 0:
        raise ValueError("counts must be non-negative")
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(b, c) + 1))
    return min(1.0, 2.0 * tail / (2.0 ** n))


def summarise(
    values: Sequence[float],
    level: float = 0.95,
    seed: int = 0,
    iterations: int = 10_000,
) -> dict:
    """The block a report prints for one condition."""
    lo, hi = bootstrap_ci(values, level=level, iterations=iterations, seed=seed)
    return {
        "n": len(values),
        "mean": mean(values),
        "stdev": stdev(values),
        "ci_low": lo,
        "ci_high": hi,
        "ci_level": level,
    }


# ---------------------------------------------------------------------------
# Paired inference, multiplicity control and power.
#
# A frontier harness compares models on the *same* items. Treating two scores
# as independent samples throws away that pairing and inflates significance,
# and testing many tasks at 0.05 manufactures a "win" out of nothing. These
# functions exist so neither mistake is available by accident.
# ---------------------------------------------------------------------------


def paired_bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    level: float = 0.95,
    iterations: int = 10_000,
    seed: int = 0,
) -> Tuple[float, float]:
    """Percentile bootstrap CI for ``mean(a) - mean(b)`` on paired items.

    Resampling is over item *indices*, not over the two vectors separately, so
    the correlation between the same item under two conditions is preserved.
    """
    if len(a) != len(b):
        raise ValueError("paired inputs must have equal length")
    if not a:
        raise ValueError("paired bootstrap of empty sequence")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be in (0, 1)")
    rng = random.Random(seed)
    n = len(a)
    deltas = []
    for _ in range(iterations):
        total = 0.0
        for _ in range(n):
            i = rng.randrange(n)
            total += a[i] - b[i]
        deltas.append(total / n)
    deltas.sort()
    alpha = (1.0 - level) / 2.0
    return (_quantile(deltas, alpha), _quantile(deltas, 1.0 - alpha))


def paired_bootstrap_p_value(
    a: Sequence[float],
    b: Sequence[float],
    iterations: int = 10_000,
    seed: int = 0,
) -> float:
    """Two-sided bootstrap p-value for a paired mean difference.

    The null is imposed by centring the differences at zero, then asking how
    often a resampled mean is at least as extreme as the observed one. This is
    the bootstrap analogue of a sign-flip test and agrees with McNemar in
    direction, without assuming exchangeability of items.
    """
    if len(a) != len(b):
        raise ValueError("paired inputs must have equal length")
    if not a:
        raise ValueError("paired bootstrap of empty sequence")
    n = len(a)
    diffs = [x - y for x, y in zip(a, b)]
    observed = abs(sum(diffs) / n)
    if observed == 0.0:
        return 1.0
    rng = random.Random(seed)
    hits = 0
    for _ in range(iterations):
        total = 0.0
        for _ in range(n):
            # Centre, then randomise the sign: the distribution of the mean
            # under "no effect" for a paired design.
            d = diffs[rng.randrange(n)]
            sign = 1.0 if rng.random() < 0.5 else -1.0
            total += abs(d) * sign
        if abs(total / n) >= observed:
            hits += 1
    return hits / iterations


def holm_bonferroni(pvalues: Sequence[float]) -> list:
    """Holm-Bonferroni adjusted p-values, order preserved.

    Uniformly more powerful than Bonferroni and still controls the
    family-wise error rate, which is the right guarantee when a report shows
    "model beat baseline on 4 of 6 tasks".
    """
    m = len(pvalues)
    if m == 0:
        return []
    for p in pvalues:
        if not 0.0 <= p <= 1.0:
            raise ValueError("p-values must be in [0, 1]")
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        scaled = min(1.0, (m - rank) * pvalues[idx])
        running = max(running, scaled)
        adjusted[idx] = running
    return adjusted


def _z(p: float) -> float:
    from statistics import NormalDist

    return NormalDist().inv_cdf(p)


def minimum_detectable_effect(
    n: int,
    baseline: float = 0.5,
    alpha: float = 0.05,
    power: float = 0.8,
) -> float:
    """Smallest accuracy difference this item count could detect.

    Two-proportion normal approximation, unpaired. It is reported next to a
    score so a reader can see that, say, 20 items cannot resolve a 5-point gap
    no matter how many models are ranked on them.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0.0 < baseline < 1.0:
        raise ValueError("baseline must be in (0, 1)")
    if not 0.0 < alpha < 0.5 or not 0.0 < power < 1.0:
        raise ValueError("alpha must be in (0, 0.5) and power in (0, 1)")
    variance = 2.0 * baseline * (1.0 - baseline)
    return (_z(1.0 - alpha / 2.0) + _z(power)) * math.sqrt(variance / n)


def required_n(
    delta: float,
    baseline: float = 0.5,
    alpha: float = 0.05,
    power: float = 0.8,
) -> int:
    """Items per condition needed to detect ``delta`` at the given power."""
    if delta <= 0.0:
        raise ValueError("delta must be positive")
    variance = 2.0 * baseline * (1.0 - baseline)
    z = _z(1.0 - alpha / 2.0) + _z(power)
    return int(math.ceil(variance * (z / delta) ** 2))


def standard_error(values: Sequence[float]) -> float:
    n = len(values)
    if n < 2:
        return 0.0
    return stdev(values) / math.sqrt(n)
