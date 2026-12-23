"""Multi-model comparison: item alignment and multiplicity control."""

import pytest

from equalizer.compare import ComparisonError, compare_reports, render_comparison


def _report(model, task_rows):
    """task_rows: {task: {example_id: value}}"""
    results = []
    for task, rows in task_rows.items():
        values = list(rows.values())
        results.append(
            {
                "task": task,
                "n": len(rows),
                "score": sum(values) / len(values),
                "metric": "accuracy",
                "scores": [{"example_id": k, "value": v, "passed": bool(v), "detail": {}} for k, v in rows.items()],
            }
        )
    return {"manifest": {"model": model}, "results": results}


def test_delta_and_sign():
    a = _report("A", {"t": {"x": 1, "y": 1, "z": 0}})
    b = _report("B", {"t": {"x": 0, "y": 0, "z": 0}})
    result = compare_reports(a, b, iterations=300)
    row = result["comparisons"][0]
    assert row["delta"] == pytest.approx(2 / 3)
    assert row["score_a"] == pytest.approx(2 / 3)
    assert row["score_b"] == pytest.approx(0.0)
    assert result["wins"]["A"] == 1


def test_alignment_is_by_id_not_position():
    # A and B share only b and c. An implementation that zipped by position
    # would compare a with b and report a completely different n.
    a = _report("A", {"t": {"a": 1, "b": 0, "c": 1}})
    b = _report("B", {"t": {"b": 0, "c": 1, "d": 1}})
    result = compare_reports(a, b, iterations=200)
    row = result["comparisons"][0]
    assert row["n"] == 2
    assert row["excluded_a"] == 1
    assert row["excluded_b"] == 1
    assert row["delta"] == pytest.approx(0.0)


def test_discordant_counts_feed_mcnemar():
    items = {"i%d" % i: 1 for i in range(6)}
    items.update({"j%d" % i: 1 for i in range(4)})
    b_items = {"i%d" % i: 0 for i in range(6)}
    b_items.update({"j%d" % i: 1 for i in range(4)})
    result = compare_reports(_report("A", {"t": items}), _report("B", {"t": b_items}), iterations=200)
    row = result["comparisons"][0]
    assert (row["mcnemar_b"], row["mcnemar_c"]) == (0, 6)
    assert row["p_value"] == pytest.approx(0.03125)


def test_holm_correction_across_tasks():
    # Two identical tasks, each p=0.03125. After Holm both become 0.0625, so
    # neither survives alpha=0.05 -- which is the point of the correction.
    def build(model, offset):
        rows = {"i%d" % i: 1 for i in range(6)}
        rows.update({"j%d" % i: 1 for i in range(4)})
        return {"t1": dict(rows), "t2": dict(rows)}

    def build_b():
        rows = {"i%d" % i: 0 for i in range(6)}
        rows.update({"j%d" % i: 1 for i in range(4)})
        return {"t1": dict(rows), "t2": dict(rows)}

    result = compare_reports(_report("A", build("A", 0)), _report("B", build_b()), iterations=200)
    assert len(result["comparisons"]) == 2
    for row in result["comparisons"]:
        assert row["p_value"] == pytest.approx(0.03125)
        assert row["p_value_holm"] == pytest.approx(0.0625)
        assert row["significant_after_holm"] is False
    assert result["significant_after_holm"] == 0


def test_errors_when_nothing_is_shared():
    a = _report("A", {"t1": {"x": 1}})
    b = _report("B", {"t2": {"x": 1}})
    with pytest.raises(ComparisonError):
        compare_reports(a, b, iterations=100)


def test_errors_when_a_task_shares_no_ids():
    a = _report("A", {"t": {"x": 1}})
    b = _report("B", {"t": {"y": 1}})
    with pytest.raises(ComparisonError):
        compare_reports(a, b, iterations=100)


def test_render_contains_the_table():
    a = _report("A", {"t": {"x": 1, "y": 1}})
    b = _report("B", {"t": {"x": 0, "y": 1}})
    text = render_comparison(compare_reports(a, b, iterations=200))
    assert "| task |" in text
    assert "`t`" in text
    assert "Wins:" in text
