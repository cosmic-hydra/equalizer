"""Content-addressed response cache.

Every generation is keyed by a hash of everything that could change the
output: model identity, prompt, sample count, temperature, stop sequences and
sampling seed. Two runs that would produce the same output therefore read the
same cache entry, and a run interrupted at item 900 resumes at item 900 rather
than starting over.

The cache is also what makes a report verifiable for a *real* model. Replaying
a non-fixture report costs nothing, because every response is already on disk.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from .types import Request

CACHE_VERSION = 1


def request_key(model_id: str, request: Request) -> str:
    """Stable SHA-256 over every input that determines the output."""
    payload = {
        "v": CACHE_VERSION,
        "model": model_id,
        "prompt": request.prompt,
        "n": request.n,
        "temperature": request.temperature,
        "stop": list(request.stop),
        "seed": request.seed,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    writes: int = 0
    errors: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total else 0.0

    def as_dict(self) -> Dict[str, float]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "writes": self.writes,
            "errors": self.errors,
            "hit_rate": self.hit_rate(),
        }


class ResponseCache:
    """A two-level directory tree of JSON entries.

    Sharded by the first two hex characters so a few hundred thousand entries
    stay in reasonably sized directories. Writes go through a temporary file
    and ``os.replace``, so a crash cannot leave a half-written entry that a
    later run would read as truth.
    """

    def __init__(self, root: str, enabled: bool = True):
        self.root = root
        self.enabled = enabled
        self.stats = CacheStats()
        if enabled:
            os.makedirs(root, exist_ok=True)

    def _path(self, key: str) -> str:
        return os.path.join(self.root, key[:2], key[2:4], key + ".json")

    def get(self, key: str) -> Optional[List[str]]:
        if not self.enabled:
            return None
        path = self._path(key)
        try:
            with open(path, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
        except FileNotFoundError:
            with self.stats._lock:
                self.stats.misses += 1
            return None
        except (OSError, ValueError):
            with self.stats._lock:
                self.stats.errors += 1
                self.stats.misses += 1
            return None
        samples = payload.get("samples")
        if not isinstance(samples, list):
            with self.stats._lock:
                self.stats.errors += 1
                self.stats.misses += 1
            return None
        with self.stats._lock:
            self.stats.hits += 1
        return [str(s) for s in samples]

    def put(self, key: str, samples: Sequence[str], model_id: str, request: Request) -> None:
        if not self.enabled:
            return
        path = self._path(key)
        directory = os.path.dirname(path)
        payload = {
            "v": CACHE_VERSION,
            "model": model_id,
            "n": request.n,
            "temperature": request.temperature,
            "seed": request.seed,
            "samples": list(samples),
        }
        try:
            os.makedirs(directory, exist_ok=True)
            fd, tmp = tempfile.mkstemp(dir=directory, suffix=".tmp")
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(payload, fh, sort_keys=True)
                os.replace(tmp, path)
            except BaseException:
                if os.path.exists(tmp):
                    os.unlink(tmp)
                raise
        except OSError:
            with self.stats._lock:
                self.stats.errors += 1
            return
        with self.stats._lock:
            self.stats.writes += 1


def clear_cache(root: str) -> int:
    """Delete every cached entry. Returns the number of files removed."""
    removed = 0
    for dirpath, _dirnames, filenames in os.walk(root):
        for name in filenames:
            if name.endswith(".json"):
                try:
                    os.unlink(os.path.join(dirpath, name))
                    removed += 1
                except OSError:
                    pass
    return removed
