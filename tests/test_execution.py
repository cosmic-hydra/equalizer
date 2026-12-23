"""Instrumented model and bounded parallelism."""

import json

import pytest

from equalizer.cache import ResponseCache, request_key
from equalizer.execution import InstrumentedModel, Tracer, parallel_map
from equalizer.models import FixtureModel, ModelError
from equalizer.types import Request


class FlakyModel:
    name = "flaky"
    is_fixture = False

    def __init__(self, failures: int, then: str = "ok"):
        self.failures = failures
        self.calls = 0
        self.then = then

    def generate(self, request):
        self.calls += 1
        if self.calls <= self.failures:
            raise ModelError("transient")
        return [self.then]


class ExplodingModel:
    name = "boom"
    is_fixture = False

    def generate(self, request):
        raise ValueError("a bug, not a transient failure")


def _req(**kw):
    base = dict(prompt="p", n=1, meta={"task": "t", "condition": "", "example_id": "e"})
    base.update(kw)
    return Request(**base)


def test_retries_until_success():
    model = InstrumentedModel(FlakyModel(failures=2), retries=3, retry_base_seconds=0.0)
    assert model.generate(_req()) == ["ok"]
    assert model.stats.retries == 2
    assert model.stats.failures == 2
    assert model.stats.calls == 1


def test_retries_exhausted_raises():
    model = InstrumentedModel(FlakyModel(failures=5), retries=1, retry_base_seconds=0.0)
    with pytest.raises(ModelError):
        model.generate(_req())


def test_non_model_errors_are_not_retried():
    model = InstrumentedModel(ExplodingModel(), retries=3, retry_base_seconds=0.0)
    with pytest.raises(ValueError):
        model.generate(_req())
    # A scoring/config bug must surface immediately, not be retried into success.
    assert model.stats.retries == 0


def test_cache_hit_skips_the_underlying_model(tmp_path):
    inner = FixtureModel({("t", "", "e"): ["a"]})
    cache = ResponseCache(str(tmp_path))
    model = InstrumentedModel(inner, cache=cache)
    model.generate(_req())
    first_calls = inner.calls
    assert model.generate(_req()) == ["a"]
    assert inner.calls == first_calls  # no second call
    assert model.stats.cache_hits == 1


def test_cache_miss_keyed_on_seed(tmp_path):
    inner = FixtureModel({("t", "", "e"): ["a"]})
    cache = ResponseCache(str(tmp_path))
    model = InstrumentedModel(inner, cache=cache)
    model.generate(_req(seed=1))
    model.generate(_req(seed=2))
    assert inner.calls == 2
    assert cache.stats.hits == 0


def test_trace_records_every_call(tmp_path):
    path = str(tmp_path / "trace.jsonl")
    inner = FixtureModel({("t", "", "e"): ["a"]})
    cache = ResponseCache(str(tmp_path / "cache"))
    model = InstrumentedModel(inner, cache=cache, tracer=Tracer(path))
    model.generate(_req())
    model.generate(_req())
    with open(path, "r", encoding="utf-8") as fh:
        lines = [json.loads(line) for line in fh if line.strip()]
    assert len(lines) == 2
    assert lines[0]["cached"] is False
    assert lines[1]["cached"] is True
    assert lines[0]["samples"] == ["a"]
    assert lines[0]["example_id"] == "e"


def test_parallel_map_preserves_order():
    # Delay larger items more than small ones so completion order is reversed.
    def slow(i):
        import time

        time.sleep((6 - i) * 0.01)
        return i

    assert parallel_map(slow, list(range(5)), workers=5) == [0, 1, 2, 3, 4]


def test_parallel_map_matches_sequential():
    fn = lambda i: i * i  # noqa: E731
    items = list(range(40))
    assert parallel_map(fn, items, workers=8) == parallel_map(fn, items, workers=1)


def test_parallel_map_propagates_errors():
    def boom(i):
        if i == 3:
            raise RuntimeError("bad item")
        return i

    with pytest.raises(RuntimeError):
        parallel_map(boom, list(range(6)), workers=4)


def test_parallel_map_handles_empty_and_singleton():
    assert parallel_map(lambda x: x, [], workers=4) == []
    assert parallel_map(lambda x: x + 1, [1], workers=4) == [2]
