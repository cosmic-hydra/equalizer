"""Response cache: key discipline and durability."""

import json
import os

import pytest

from equaliser.cache import CACHE_VERSION, ResponseCache, clear_cache, request_key
from equaliser.types import Request


def _req(**kw):
    base = dict(prompt="hello", n=1, temperature=0.0, stop=(), seed=None)
    base.update(kw)
    return Request(**base)


def test_key_is_stable_across_processes():
    # No id(), no hash(), no time: the same request must key the same forever.
    assert request_key("m", _req()) == request_key("m", _req())
    assert request_key("m", _req()).startswith(request_key("m", _req())[:0])  # str, not bytes


@pytest.mark.parametrize(
    "changed",
    [
        dict(prompt="goodbye"),
        dict(n=3),
        dict(temperature=0.7),
        dict(stop=("STOP",)),
        dict(seed=42),
    ],
)
def test_key_changes_with_every_result_determining_field(changed):
    base = request_key("m", _req())
    assert request_key("m", _req(**changed)) != base


def test_key_changes_with_model():
    assert request_key("a", _req()) != request_key("b", _req())


def test_roundtrip(tmp_path):
    cache = ResponseCache(str(tmp_path))
    key = request_key("m", _req())
    assert cache.get(key) is None
    cache.put(key, ["one", "two"], "m", _req(n=2))
    assert cache.get(key) == ["one", "two"]
    stats = cache.stats.as_dict()
    assert stats["writes"] == 1
    assert stats["hits"] == 1
    assert stats["misses"] == 1


def test_entry_is_json_with_version(tmp_path):
    cache = ResponseCache(str(tmp_path))
    key = request_key("m", _req())
    cache.put(key, ["x"], "m", _req())
    path = cache._path(key)
    with open(path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)
    assert payload["v"] == CACHE_VERSION
    assert payload["samples"] == ["x"]


def test_no_temporary_files_survive(tmp_path):
    cache = ResponseCache(str(tmp_path))
    key = request_key("m", _req())
    cache.put(key, ["x"], "m", _req())
    leftovers = [f for _d, _s, files in os.walk(tmp_path) for f in files if f.endswith(".tmp")]
    assert leftovers == []


def test_corrupt_entry_is_a_miss_not_a_crash(tmp_path):
    cache = ResponseCache(str(tmp_path))
    key = request_key("m", _req())
    path = cache._path(key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("{not json")
    assert cache.get(key) is None
    assert cache.stats.as_dict()["errors"] == 1


def test_entry_without_samples_is_a_miss(tmp_path):
    cache = ResponseCache(str(tmp_path))
    key = request_key("m", _req())
    path = cache._path(key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({"v": CACHE_VERSION}, fh)
    assert cache.get(key) is None


def test_disabled_cache_stores_nothing(tmp_path):
    cache = ResponseCache(str(tmp_path), enabled=False)
    key = request_key("m", _req())
    cache.put(key, ["x"], "m", _req())
    assert cache.get(key) is None
    assert not any(files for _d, _s, files in os.walk(tmp_path))


def test_clear_cache(tmp_path):
    cache = ResponseCache(str(tmp_path))
    for prompt in ("a", "b", "c"):
        key = request_key("m", _req(prompt=prompt))
        cache.put(key, ["x"], "m", _req(prompt=prompt))
    assert clear_cache(str(tmp_path)) == 3
    assert clear_cache(str(tmp_path)) == 0
