"""Conveyor belt: caching, retries, tracing and bounded parallelism.

Tasks describe *what* to score. This module decides how the calls actually go
out, so a slow provider, a 429 or a dead connection cannot corrupt a run or
silently drop an item.
"""

from __future__ import annotations

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, TypeVar

from .cache import ResponseCache, request_key
from .models import ModelError
from .types import Request

T = TypeVar("T")
R = TypeVar("R")


# ---------------------------------------------------------------------------
# Tracing
# ---------------------------------------------------------------------------


class Tracer:
    """Append-only JSONL record of every generation.

    One line per call: what was asked, what came back, how long it took and
    whether it came from cache. This is the file you open when a score looks
    wrong — without it, error analysis is guesswork.
    """

    def __init__(self, path: str):
        self.path = path
        self._lock = threading.Lock()
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        open(self.path, "w", encoding="utf-8").close()

    def write(self, event: Dict[str, Any]) -> None:
        line = json.dumps(event, sort_keys=True, default=str)
        with self._lock:
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")


# ---------------------------------------------------------------------------
# Instrumented model
# ---------------------------------------------------------------------------


@dataclass
class RunStats:
    calls: int = 0
    retries: int = 0
    failures: int = 0
    cache_hits: int = 0
    total_latency_ms: float = 0.0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "calls": self.calls,
            "retries": self.retries,
            "failures": self.failures,
            "cache_hits": self.cache_hits,
            "total_latency_ms": round(self.total_latency_ms, 3),
            "mean_latency_ms": round(self.total_latency_ms / self.calls, 3) if self.calls else 0.0,
        }


class InstrumentedModel:
    """Wraps an adapter with caching, retry-with-backoff, and tracing.

    Retries are bounded and jittered from a seeded RNG, so a re-run of a flaky
    endpoint follows the same schedule rather than thundering in lockstep.
    Only ``ModelError`` is retried: a scoring bug must not be retried into
    apparent success.
    """

    def __init__(
        self,
        inner: Any,
        cache: Optional[ResponseCache] = None,
        retries: int = 2,
        retry_base_seconds: float = 0.5,
        tracer: Optional[Tracer] = None,
        timeout_seconds: Optional[float] = None,
        seed: int = 0,
    ):
        self.inner = inner
        self.name = getattr(inner, "name", "unknown")
        self.is_fixture = bool(getattr(inner, "is_fixture", False))
        self.cache = cache
        self.retries = max(0, int(retries))
        self.retry_base_seconds = retry_base_seconds
        self.tracer = tracer
        self.timeout_seconds = timeout_seconds
        self.seed = seed
        self.stats = RunStats()

    def _key(self, request: Request) -> str:
        # The model name, never id(): a process-local object id would make every
        # run a cache miss and quietly turn the cache into a no-op.
        return request_key(self.name, request)

    def generate(self, request: Request) -> List[str]:
        key = self._key(request)
        started = time.perf_counter()
        if self.cache is not None:
            cached = self.cache.get(key)
            if cached is not None:
                elapsed = (time.perf_counter() - started) * 1000.0
                with self.stats._lock:
                    self.stats.calls += 1
                    self.stats.cache_hits += 1
                    self.stats.total_latency_ms += elapsed
                self._trace(request, cached, elapsed, cached=True)
                return cached

        attempt = 0
        last_error: Optional[Exception] = None
        while attempt <= self.retries:
            try:
                samples = self.inner.generate(request)
                if not samples:
                    raise ModelError("adapter returned no samples")
                break
            except ModelError as exc:
                last_error = exc
                with self.stats._lock:
                    self.stats.failures += 1
                if attempt == self.retries:
                    raise
                with self.stats._lock:
                    self.stats.retries += 1
                # Seeded, bounded exponential backoff.
                delay = self.retry_base_seconds * (2 ** attempt)
                delay *= 0.5 + ((self.seed + attempt) % 100) / 100.0
                time.sleep(min(delay, 30.0))
                attempt += 1
        else:  # pragma: no cover - loop always breaks or raises
            raise last_error or ModelError("generation failed")

        elapsed = (time.perf_counter() - started) * 1000.0
        with self.stats._lock:
            self.stats.calls += 1
            self.stats.total_latency_ms += elapsed
        if self.cache is not None:
            self.cache.put(key, samples, self.name, request)
        self._trace(request, samples, elapsed, cached=False)
        return list(samples)

    def _trace(self, request: Request, samples: Sequence[str], elapsed_ms: float, cached: bool) -> None:
        if self.tracer is None:
            return
        meta = dict(request.meta or {})
        self.tracer.write(
            {
                "task": meta.get("task", ""),
                "condition": meta.get("condition", ""),
                "example_id": meta.get("example_id", ""),
                "model": self.name,
                "n": request.n,
                "temperature": request.temperature,
                "seed": request.seed,
                "cached": cached,
                "latency_ms": round(elapsed_ms, 3),
                "prompt_chars": len(request.prompt),
                "samples": list(samples),
            }
        )


# ---------------------------------------------------------------------------
# Parallel map
# ---------------------------------------------------------------------------


def parallel_map(
    fn: Callable[[T], R],
    items: Sequence[T],
    workers: int = 1,
    description: str = "",
) -> List[R]:
    """Apply ``fn`` over ``items``, preserving input order.

    ``workers=1`` runs inline with no thread machinery, which keeps the
    deterministic path byte-identical to the parallel one. Results are placed
    by index, so concurrency can never reorder scores relative to examples —
    the mistake that would silently mismatch a prediction with its target.
    """
    if workers is None or workers <= 1 or len(items) <= 1:
        return [fn(item) for item in items]
    results: List[Any] = [None] * len(items)
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
        futures = {pool.submit(fn, item): i for i, item in enumerate(items)}
        try:
            for future, index in futures.items():
                results[index] = future.result()
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return results
