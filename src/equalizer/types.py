"""Core data types shared by every task, model adapter and reporter."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple


@dataclass(frozen=True)
class Citation:
    """Provenance for a task. A task without a citation is not allowed."""

    title: str
    authors: str
    year: int
    venue: str = ""
    url: str = ""

    def __str__(self) -> str:
        parts = [f"{self.authors} ({self.year}). {self.title}."]
        if self.venue:
            parts.append(self.venue)
        if self.url:
            parts.append(self.url)
        return " ".join(parts)


@dataclass(frozen=True)
class Example:
    """One evaluation item.

    ``target`` is the reference answer in canonical form. ``meta`` carries
    task-specific data (documents, candidate tests, positions) that the grader
    needs but the model must not see verbatim.
    """

    id: str
    input: str
    target: str
    meta: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Request:
    """A single generation request handed to a model adapter.

    ``meta`` is harness-side routing information. A real model adapter ignores
    it; the fixture adapter uses it to look up recorded outputs. It is never
    spliced into ``prompt``.

    ``seed`` is part of the cache key when set, so a sampling run can be
    replayed exactly. Adapters that cannot honour a seed ignore it.
    """

    prompt: str
    n: int = 1
    temperature: float = 0.0
    stop: Sequence[str] = ()
    seed: Optional[int] = None
    meta: Mapping[str, Any] = field(default_factory=dict)


@dataclass
class Prediction:
    """What a model produced for one example."""

    example_id: str
    samples: List[str] = field(default_factory=list)
    meta: Dict[str, Any] = field(default_factory=dict)

    @property
    def text(self) -> str:
        return self.samples[0] if self.samples else ""


@dataclass
class Score:
    """The graded outcome for one example."""

    example_id: str
    value: float
    passed: bool
    detail: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TaskResult:
    """Per-example outcome plus the aggregate the paper reports."""

    task: str
    model: str
    metric: str
    score: float
    n: int
    scores: List[Score] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def stable_hash(payload: Any) -> str:
    """Deterministic SHA-256 over a JSON-serialisable payload."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def normalise_answer(text: str) -> str:
    """Canonical form used by every exact-match grader.

    Lowercase, strip punctuation at the edges, collapse internal whitespace,
    drop a trailing period, and strip thousands separators inside numbers.
    Deliberately conservative: it must not make different answers equal.
    """
    import re

    if text is None:
        return ""
    s = text.strip()
    # Take the last non-empty line: fixtures and models both tend to end with
    # the answer, and CoT prompts end with "The answer is X".
    if "\n" in s:
        for line in reversed(s.splitlines()):
            if line.strip():
                s = line.strip()
                break
    s = s.lower().strip()
    m = re.search(r"answer\s*(?:is|:)\s*(.+)", s)
    if m:
        s = m.group(1)
    s = s.strip().strip(".!?,;:\"'`")
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"\s+", " ", s)
    if s.startswith("$"):
        s = s[1:].strip()
    return s


def first_number(text: str) -> Optional[str]:
    """Extract the final numeric literal, if any, for numeric graders."""
    import re

    if not text:
        return None
    matches = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return matches[-1] if matches else None
