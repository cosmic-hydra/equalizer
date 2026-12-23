"""Spec-driven tasks: bring a benchmark without changing core code."""

import json

import pytest

from equaliser.data import JsonlTask, load_jsonl, load_task_spec
from equaliser.models import FixtureModel

SPEC = {
    "name": "my-qa",
    "prompt": "Q: {input}\nA:",
    "graders": ["exact"],
    "citation": {"title": "My QA", "authors": "Me", "year": 2025},
}


def _write(tmp_path, rows, spec=None):
    data = tmp_path / "data.jsonl"
    data.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    payload = dict(SPEC if spec is None else spec)
    payload["data"] = "data.jsonl"
    path = tmp_path / "task.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return str(path)


def test_load_jsonl(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\n\n{"a": 2}\n', encoding="utf-8")
    assert load_jsonl(str(path)) == [{"a": 1}, {"a": 2}]


def test_load_jsonl_reports_the_line(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"a": 1}\nnot json\n', encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        load_jsonl(str(path))
    assert ":2" in str(exc.value)


def test_load_jsonl_rejects_empty(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text("\n\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_jsonl(str(path))


def test_spec_requires_keys(tmp_path):
    path = tmp_path / "t.json"
    path.write_text(json.dumps({"name": "x"}), encoding="utf-8")
    with pytest.raises(ValueError) as exc:
        load_task_spec(str(path))
    assert "prompt" in str(exc.value)


def test_spec_rejects_unknown_grader(tmp_path):
    spec = dict(SPEC, graders=["exact", "trust-me-bro"])
    path = _write(tmp_path, [{"input": "a", "target": "a"}], spec)
    with pytest.raises(ValueError) as exc:
        load_task_spec(path)
    assert "trust-me-bro" in str(exc.value)


def test_task_runs_end_to_end(tmp_path):
    rows = [{"id": "q1", "input": "2+2", "target": "4"}, {"id": "q2", "input": "3+3", "target": "6"}]
    spec = load_task_spec(_write(tmp_path, rows))
    task = JsonlTask(spec)
    assert [e.id for e in task.examples()] == ["q1", "q2"]
    assert task.prompt(task.examples()[0]) == "Q: 2+2\nA:"
    model = FixtureModel({("my-qa", "", "q1"): ["4"], ("my-qa", "", "q2"): ["7"]})
    result = task.evaluate(model)
    assert result.n == 2
    assert result.score == pytest.approx(0.5)
    assert result.extra["citation"].startswith("Me (2025)")


def test_task_honours_numeric_grader(tmp_path):
    rows = [{"id": "q1", "input": "what is 2+2", "target": "4"}]
    spec = load_task_spec(_write(tmp_path, rows, dict(SPEC, graders=["numeric"])))
    task = JsonlTask(spec)
    model = FixtureModel({("my-qa", "", "q1"): ["The answer is 4."]})
    assert task.evaluate(model).score == pytest.approx(1.0)


def test_spec_task_has_no_fixture_table(tmp_path):
    rows = [{"input": "a", "target": "a"}]
    task = JsonlTask(load_task_spec(_write(tmp_path, rows)))
    with pytest.raises(NotImplementedError):
        task.fixture_table()
