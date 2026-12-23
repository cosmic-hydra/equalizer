"""Calibration: is the model's confidence worth anything?

An accuracy number says how often a model is right. It says nothing about
whether the model *knew*. A frontier harness reports both, because the
deployment question is usually "can I trust the confident answers", and an
uncalibrated model that is right 80% of the time can still be wrong on half of
the answers it is sure about.

These are the standard definitions from Guo et al. (2017), "On Calibration of
Modern Neural Networks" (arXiv:1706.04599):

    ECE  = sum_b (n_b / N) * |acc(b) - conf(b)|
    MCE  = max_b |acc(b) - conf(b)|
    Brier = mean((conf_i - y_i)^2)

Nothing here needs a model call. It needs a confidence per item, and a task
that can produce one honestly.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple


def _validate(confidences: Sequence[float], outcomes: Sequence[float]) -> None:
    if len(confidences) != len(outcomes):
        raise ValueError("confidences and outcomes must have equal length")
    if not confidences:
        raise ValueError("calibration of empty sequence")
    for c in confidences:
        if not 0.0 <= c <= 1.0:
            raise ValueError("confidence out of [0, 1]: %r" % (c,))
    for y in outcomes:
        if y not in (0, 1, 0.0, 1.0):
            raise ValueError("outcome must be 0 or 1: %r" % (y,))


def brier_score(confidences: Sequence[float], outcomes: Sequence[float]) -> float:
    """Mean squared error between confidence and correctness. Lower is better."""
    _validate(confidences, outcomes)
    return sum((c - float(y)) ** 2 for c, y in zip(confidences, outcomes)) / len(confidences)


def reliability_table(
    confidences: Sequence[float],
    outcomes: Sequence[float],
    bins: int = 10,
) -> List[Dict[str, float]]:
    """Per-bin count, mean confidence and empirical accuracy.

    Empty bins are omitted rather than reported as zero, because a bin with no
    items carries no evidence about calibration.
    """
    _validate(confidences, outcomes)
    if bins < 1:
        raise ValueError("bins must be positive")
    buckets: Dict[int, List[Tuple[float, float]]] = {}
    for c, y in zip(confidences, outcomes):
        index = min(int(c * bins), bins - 1)
        buckets.setdefault(index, []).append((c, float(y)))
    rows = []
    for index in sorted(buckets):
        pairs = buckets[index]
        n = len(pairs)
        mean_conf = sum(p[0] for p in pairs) / n
        mean_acc = sum(p[1] for p in pairs) / n
        rows.append(
            {
                "bin_low": round(index / bins, 6),
                "bin_high": round((index + 1) / bins, 6),
                "n": n,
                "confidence": mean_conf,
                "accuracy": mean_acc,
                "gap": mean_acc - mean_conf,
            }
        )
    return rows


def expected_calibration_error(
    confidences: Sequence[float],
    outcomes: Sequence[float],
    bins: int = 10,
) -> float:
    """Weighted mean absolute gap between confidence and accuracy."""
    _validate(confidences, outcomes)
    total = len(confidences)
    return sum(abs(row["gap"]) * row["n"] for row in reliability_table(confidences, outcomes, bins)) / total


def maximum_calibration_error(
    confidences: Sequence[float],
    outcomes: Sequence[float],
    bins: int = 10,
) -> float:
    """Worst bin. The number that matters when a bad bin is a bad decision."""
    _validate(confidences, outcomes)
    rows = reliability_table(confidences, outcomes, bins)
    return max(abs(row["gap"]) for row in rows) if rows else 0.0


def calibration_summary(
    confidences: Sequence[float],
    outcomes: Sequence[float],
    bins: int = 10,
) -> Dict[str, object]:
    """The block a report prints, with an explicit reading of the result."""
    _validate(confidences, outcomes)
    ece = expected_calibration_error(confidences, outcomes, bins)
    rows = reliability_table(confidences, outcomes, bins)
    overconfident = sum(row["gap"] for row in rows if row["gap"] < 0)
    underconfident = sum(row["gap"] for row in rows if row["gap"] > 0)
    if ece < 0.05:
        verdict = "well calibrated (ECE < 0.05)"
    elif ece < 0.10:
        verdict = "mildly miscalibrated (0.05 <= ECE < 0.10)"
    else:
        verdict = "miscalibrated (ECE >= 0.10)"
    return {
        "n": len(confidences),
        "bins": bins,
        "ece": ece,
        "mce": maximum_calibration_error(confidences, outcomes, bins),
        "brier": brier_score(confidences, outcomes),
        "reliability": rows,
        "direction": "overconfident" if overconfident < underconfident else "underconfident"
        if underconfident else "balanced",
        "verdict": verdict,
    }
