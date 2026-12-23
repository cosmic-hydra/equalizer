"""Runner, manifest and CLI tests."""

import json
import os

import pytest

from equalizer.cli import main
from equalizer.models import FixtureModel, ModelError
from equalizer.registry import all_tasks, resolve
from equalizer.runner import build_fixture_model, run_tasks


def test_every_registered_task_has_a_citation():
    for task in all_tasks():
        assert task.paper is not None
        assert task.paper.year >= 2000
        assert task.paper.title
        assert task.fixture_table()


def test_resolve_rejects_unknown_names():
    with pytest.raises(KeyError):
        resolve(["no-such-task"])


def test_resolve_preserves_requested_order():
    names = ["react-tool-use", "cot-reasoning"]
    assert [t.name for t in resolve(names)] == names


def test_runs_are_deterministic():
    tasks = all_tasks()
    first = run_tasks(tasks, build_fixture_model(tasks))
    second = run_tasks(tasks, build_fixture_model(tasks))
    assert [r.score for r in first.results] == [r.score for r in second.results]
    assert [r.extra["interval"] for r in first.results] == [r.extra["interval"] for r in second.results]


def test_manifest_config_hash_is_stable_and_content_addressed():
    tasks = resolve(["cot-reasoning"])
    a = run_tasks(tasks, build_fixture_model(tasks), seed=0)
    b = run_tasks(tasks, build_fixture_model(tasks), seed=0)
    c = run_tasks(tasks, build_fixture_model(tasks), seed=1)
    assert a.manifest["config_hash"] == b.manifest["config_hash"]
    # A different seed is a different configuration and must not share a hash.
    assert a.manifest["config_hash"] != c.manifest["config_hash"]


def test_manifest_records_the_essentials():
    tasks = resolve(["pass-at-k"])
    run = run_tasks(tasks, build_fixture_model(tasks))
    m = run.manifest
    for key in ("equalizer_version", "git_sha", "python", "platform", "started_at", "finished_at"):
        assert m[key], key
    assert m["is_fixture"] is True


def test_fixture_model_refuses_to_invent_an_output():
    model = FixtureModel({("t", "", "x"): ["a"]})
    from equalizer.types import Request

    with pytest.raises(ModelError):
        model.generate(Request(prompt="p", meta={"task": "t", "condition": "", "example_id": "missing"}))


def test_fixture_model_cycles_samples_deterministically():
    from equalizer.types import Request

    model = FixtureModel({("t", "", "x"): ["a", "b"]})
    samples = model.generate(Request(prompt="p", n=5, meta={"task": "t", "condition": "", "example_id": "x"}))
    assert samples == ["a", "b", "a", "b", "a"]


def test_limit_caps_the_denominator():
    tasks = resolve(["lost-in-the-middle"])
    full = run_tasks(tasks, build_fixture_model(tasks))
    capped = run_tasks(tasks, build_fixture_model(tasks), limit=9)
    assert full.results[0].n == 30
    assert capped.results[0].n == 9


def test_cli_run_then_verify_roundtrip(tmp_path, capsys):
    out = str(tmp_path)
    assert main(["run", "--tasks", "self-refine", "--out", out]) == 0
    capsys.readouterr()
    reports = [f for f in os.listdir(out) if f.endswith(".json")]
    assert len(reports) == 1
    path = os.path.join(out, reports[0])
    assert main(["verify", path]) == 0
    assert "PASS" in capsys.readouterr().out


def test_cli_verify_detects_tampering(tmp_path, capsys):
    out = str(tmp_path)
    main(["run", "--tasks", "cot-reasoning", "--out", out])
    capsys.readouterr()
    path = os.path.join(out, [f for f in os.listdir(out) if f.endswith(".json")][0])
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    payload["results"][0]["score"] = 0.999
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    assert main(["verify", path]) == 1
    assert "FAIL" in capsys.readouterr().out


def test_cli_list(capsys):
    assert main(["list"]) == 0
    out = capsys.readouterr().out
    for task in all_tasks():
        assert task.name in out
