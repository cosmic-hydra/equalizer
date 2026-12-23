"""Run orchestration and the reproducibility manifest.

A score without a manifest is a rumour. The manifest records what was run, on
which code, with which seeds, and hashes the configuration so two reports can
be compared without trusting the prose around them.
"""

from __future__ import annotations

import datetime as _dt
import platform
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from . import __version__
from .cache import ResponseCache
from .execution import InstrumentedModel, Tracer
from .models import FixtureModel
from .stats import minimum_detectable_effect, summarise
from .types import TaskResult, stable_hash


def _git_sha() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=_repo_root(),
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip() if out.returncode == 0 else "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _repo_root() -> str:
    import os

    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def build_fixture_model(tasks: Sequence[Any]) -> FixtureModel:
    """Merge every task's recorded outputs into one adapter."""
    table: Dict[Any, Any] = {}
    for task in tasks:
        try:
            task_table = task.fixture_table()
        except NotImplementedError:
            continue
        overlap = set(table) & set(task_table)
        if overlap:
            raise ValueError("fixture keys collide across tasks: %r" % (sorted(overlap)[:3],))
        table.update(task_table)
    return FixtureModel(table)


@dataclass
class Run:
    results: List[TaskResult] = field(default_factory=list)
    manifest: Dict[str, Any] = field(default_factory=dict)

    @property
    def fixture(self) -> bool:
        return bool(self.manifest.get("is_fixture"))

    def as_dict(self) -> Dict[str, Any]:
        return {
            "manifest": self.manifest,
            "results": [r.as_dict() for r in self.results],
        }

    def summary(self) -> List[Dict[str, Any]]:
        rows = []
        for r in self.results:
            iv = r.extra.get("interval") or {}
            rows.append(
                {
                    "task": r.task,
                    "metric": r.metric,
                    "n": r.n,
                    "score": r.score,
                    "ci_low": iv.get("ci_low"),
                    "ci_high": iv.get("ci_high"),
                    "citation": r.extra.get("citation", ""),
                }
            )
        return rows


def run_tasks(
    tasks: Sequence[Any],
    model: Any,
    limit: Optional[int] = None,
    seed: int = 0,
    command: str = "",
    workers: int = 1,
    cache: Optional[ResponseCache] = None,
    tracer: Optional[Tracer] = None,
    retries: int = 2,
) -> Run:
    started = _dt.datetime.now(_dt.timezone.utc)
    instrumented = model if isinstance(model, InstrumentedModel) else InstrumentedModel(
        model,
        cache=None if getattr(model, "is_fixture", False) else cache,
        tracer=tracer,
        retries=retries,
        seed=seed,
    )
    results = [
        task.evaluate(instrumented, limit=limit, seed=seed, workers=workers) for task in tasks
    ]
    for result in results:
        # The smallest difference this item count could resolve at 80% power.
        # Printed next to the score so nobody ranks models on a gap the design
        # could not have detected.
        result.extra["minimum_detectable_effect"] = minimum_detectable_effect(max(1, result.n))
    finished = _dt.datetime.now(_dt.timezone.utc)
    config = {
        "tasks": [t.name for t in tasks],
        "model": getattr(model, "name", "unknown"),
        "is_fixture": bool(getattr(model, "is_fixture", False)),
        "limit": limit,
        "seed": seed,
        "workers": workers,
        "equaliser_version": __version__,
    }
    endpoint = getattr(model, "endpoint", None)
    if endpoint and not getattr(model, "is_fixture", False):
        config["endpoint"] = endpoint
    # workers is recorded but deliberately excluded from the hash: it changes how
    # fast a run finishes, never what it computes, and hashing it would make two
    # identical runs look like different experiments.
    hashed = {k: v for k, v in config.items() if k != "workers"}
    manifest = dict(
        config,
        config_hash=stable_hash(hashed),
        git_sha=_git_sha(),
        python=sys.version.split()[0],
        platform=platform.platform(),
        started_at=started.isoformat(),
        finished_at=finished.isoformat(),
        duration_seconds=(finished - started).total_seconds(),
        command=command,
        model_stats=instrumented.stats.as_dict(),
        cache_stats=instrumented.cache.stats.as_dict() if instrumented.cache is not None else None,
    )
    return Run(results=list(results), manifest=manifest)
