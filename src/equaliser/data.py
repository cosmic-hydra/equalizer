"""Bring your own benchmark.

A harness that needs a Python change to add a benchmark is a harness that
collects four benchmarks and stops. A task can be declared with a JSON spec
plus a JSONL file instead:

    {"name": "my-qa", "grader": "exact", "prompt": "Q: {input}\\nA:",
     "data": "data/my-qa.jsonl", "citation": {...}}

Grader selection is deliberately a closed list of deterministic graders. A spec
cannot name an arbitrary function or a model judge, because data files are
inputs, and an input should not be able to choose how it is scored.
"""

from __future__ import annotations

import json
import os
from typing import Any, Callable, Dict, List, Optional, Sequence

from .metrics import exact_match, numeric_match
from .types import Citation, Example, Score

GRADERS: Dict[str, Callable[[str, str], bool]] = {
    "exact": exact_match,
    "numeric": numeric_match,
}


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    """Read a JSONL file into dicts, with the line number on any failure."""
    rows: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for number, line in enumerate(fh, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise ValueError("%s:%d is not valid JSON: %s" % (path, number, exc))
            if not isinstance(row, dict):
                raise ValueError("%s:%d must be a JSON object, got %s" % (path, number, type(row).__name__))
            rows.append(row)
    if not rows:
        raise ValueError("%s contains no rows" % (path,))
    return rows


def load_task_spec(path: str) -> Dict[str, Any]:
    """Read and validate a task spec. Missing keys fail loudly, not silently."""
    with open(path, "r", encoding="utf-8") as fh:
        spec = json.load(fh)
    for key in ("name", "prompt", "data", "graders", "citation"):
        if key not in spec:
            raise ValueError("task spec %r is missing required key %r" % (path, key))
    unknown = [g for g in spec["graders"] if g not in GRADERS]
    if unknown:
        raise ValueError(
            "task spec %r names unknown grader(s) %r; available: %s"
            % (path, unknown, sorted(GRADERS))
        )
    base = os.path.dirname(os.path.abspath(path))
    spec["_data_path"] = spec["data"] if os.path.isabs(spec["data"]) else os.path.join(base, spec["data"])
    return spec


class JsonlTask:
    """A task assembled from a spec and a JSONL file at runtime.

    It exposes the same surface as a hand-written task (``examples``, ``prompt``,
    ``grade``) so the runner, reporter and comparisons treat it identically.
    Import of ``Task`` is deferred so this module stays importable on its own.
    """

    def __init__(self, spec: Dict[str, Any]):
        from .tasks.base import Task

        self._task_cls = Task
        self.spec = spec
        self.name = spec["name"]
        self.metric = spec.get("metric", "accuracy (" + "/".join(spec["graders"]) + ")")
        self.description = spec.get("description", "")
        self.requires_samples = int(spec.get("samples", 1))
        self.temperature = float(spec.get("temperature", 0.0))
        self.paper = Citation(
            title=spec["citation"].get("title", self.name),
            authors=spec["citation"].get("authors", "unknown"),
            year=int(spec["citation"].get("year", 0)),
            venue=spec["citation"].get("venue", ""),
            url=spec["citation"].get("url", ""),
        )
        self._rows = load_jsonl(spec["_data_path"])
        for key in ("input", "target"):
            if key not in self._rows[0]:
                raise ValueError(
                    "task spec %r: rows need %r; first row has %s" % (self.name, key, sorted(self._rows[0]))
                )

    def examples(self) -> List[Example]:
        out = []
        for index, row in enumerate(self._rows):
            out.append(
                Example(
                    id=str(row.get("id", "row-%d" % index)),
                    input=str(row["input"]),
                    target=str(row["target"]),
                    meta={"row": index},
                )
            )
        return out

    def prompt(self, example: Example) -> str:
        return self.spec["prompt"].format(input=example.input)

    def grade(self, example: Example, samples: Sequence[str]) -> Score:
        from .metrics import exact_match as _exact

        correct = any(
            all(GRADERS[g](sample, example.target) for g in self.spec["graders"])
            for sample in samples
        )
        return Score(
            example_id=example.id,
            value=1.0 if correct else 0.0,
            passed=correct,
            detail={"prediction": samples[0] if samples else "", "target": example.target},
        )

    def fixture_table(self):
        raise NotImplementedError(
            "spec-driven task %r has no recorded outputs; run it against a live model" % (self.name,)
        )

    def evaluate(self, model, limit=None, seed: int = 0, workers: int = 1):
        from .tasks.base import Task

        items = self.examples()
        if limit is not None:
            items = items[:limit]
        from .execution import parallel_map
        from .stats import summarise

        def one(example: Example) -> Score:
            request = self._make_request(example, seed)
            return self.grade(example, model.generate(request))

        scores = parallel_map(one, items, workers=workers)
        values = [s.value for s in scores]
        from .types import TaskResult

        result = TaskResult(
            task=self.name,
            model=getattr(model, "name", "unknown"),
            metric=self.metric,
            score=sum(values) / len(values),
            n=len(values),
            scores=scores,
        )
        result.extra.update(
            {
                "interval": summarise(values, seed=seed),
                "is_fixture": bool(getattr(model, "is_fixture", False)),
                "citation": str(self.paper),
                "note": "spec-driven task; graders: %s" % ",".join(self.spec["graders"]),
            }
        )
        return result

    def _make_request(self, example: Example, seed: int):
        from .types import Request

        return Request(
            prompt=self.prompt(example),
            n=self.requires_samples,
            temperature=self.temperature,
            seed=seed or None,
            meta={"task": self.name, "condition": "", "example_id": example.id},
        )
