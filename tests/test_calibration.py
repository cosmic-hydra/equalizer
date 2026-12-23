"""Calibration metrics, against hand-worked examples."""

import pytest

from equalizer.calibration import (
    brier_score,
    calibration_summary,
    expected_calibration_error,
    maximum_calibration_error,
    reliability_table,
)

CONF = [0.9, 0.9, 0.6, 0.6]
OUT = [1, 1, 0, 0]
# bin 0.9: n=2, conf 0.9, acc 1.0, gap +0.1
# bin 0.6: n=2, conf 0.6, acc 0.0, gap -0.6
# ECE  = 0.5*0.1 + 0.5*0.6 = 0.35
# MCE  = 0.6
# Brier = mean(0.01, 0.01, 0.36, 0.36) = 0.185


def test_ece_hand_computed():
    assert expected_calibration_error(CONF, OUT) == pytest.approx(0.35)


def test_mce_hand_computed():
    assert maximum_calibration_error(CONF, OUT) == pytest.approx(0.6)


def test_brier_hand_computed():
    assert brier_score(CONF, OUT) == pytest.approx(0.185)


def test_perfect_calibration_scores_zero():
    # Confident and always right, unconfident and always wrong.
    assert expected_calibration_error([1.0, 1.0], [1, 1]) == pytest.approx(0.0)
    assert brier_score([1.0, 1.0], [1, 1]) == pytest.approx(0.0)


def test_reliability_table_bins_and_counts():
    rows = reliability_table(CONF, OUT)
    assert [r["n"] for r in rows] == [2, 2]
    assert rows[0]["bin_low"] == pytest.approx(0.6, abs=1e-6)
    assert rows[1]["gap"] == pytest.approx(0.1)


def test_reliability_table_omits_empty_bins():
    rows = reliability_table([0.95, 0.15], [1, 0], bins=10)
    assert len(rows) == 2  # not 10


def test_confidence_of_one_lands_in_the_last_bin():
    rows = reliability_table([1.0], [1], bins=10)
    assert rows[0]["bin_high"] == pytest.approx(1.0)


def test_summary_reports_direction_and_verdict():
    summary = calibration_summary(CONF, OUT)
    assert summary["verdict"].startswith("miscalibrated")
    assert summary["direction"] in ("overconfident", "underconfident", "balanced")
    # Accuracies below confidences means overconfident.
    assert summary["direction"] == "overconfident"


def test_validation():
    with pytest.raises(ValueError):
        expected_calibration_error([0.5], [1, 0])
    with pytest.raises(ValueError):
        expected_calibration_error([1.5], [1])
    with pytest.raises(ValueError):
        expected_calibration_error([0.5], [2])
    with pytest.raises(ValueError):
        expected_calibration_error([], [])
