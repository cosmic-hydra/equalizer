"""The contract every task implements.

A task is a paper's procedure made runnable: a citation, a prompt, a grader
and the aggregation the paper reports. Tasks own their own aggregation because
papers disagree — accuracy over items, pass@k over problems, a curve over
positions. Forcing those into one shape is how harnesses start reporting a
number that belongs to no paper.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Sequence

from ..execution import parallel_map
from ..models import FixtureModel, ModelError
from ..stats import summarise
from ..types import Citation, Example, Request, Score, TaskResult


class Task(ABC):
    name: str = ""
    paper: Citation = None  # type: ignore[assignment]
    metric: str = ""
    description: str = ""
    requires_samples: int = 1
    """Samples per example the task needs to compute its metric."""

    temperature: float = 0.0
    """Sampling temperature the paper uses; 0.0 for greedy conditions."""

    @abstractmethod
    def examples(self) -> List[Example]:
        """The evaluation set, in a fixed order."""

    @abstractmethod
    def prompt(self, example: Example) -> str:
        """The prompt for one example. Must not leak ``example.target``."""

    @abstractmethod
    def grade(self, example: Example, samples: Sequence[str]) -> Score:
        """Grade the samples for one example against ``example.target``."""

    def request_for(
        self,
        example: Example,
        condition: str = "",
        n: Optional[int] = None,
        seed: Optional[int] = None,
    ) -> Request:
        """Build the request for one example under one prompt condition."""
        return Request(
            prompt=self.prompt(example),
            n=n if n is not None else self.requires_samples,
            temperature=self.temperature,
            seed=seed,
            meta={
                "task": self.name,
                "condition": condition,
                "example_id": example.id,
            },
        )

    def score_one(self, model, example: Example, condition: str = "", seed: int = 0) -> Score:
        """Generate for one example and grade it. The unit of parallel work."""
        request = self.request_for(example, condition=condition, seed=seed or None)
        samples = model.generate(request)
        if not samples:
            raise ModelError("model returned no samples for %r" % (example.id,))
        return self.grade(example, samples)

    def evaluate(
        self,
        model,
        limit: Optional[int] = None,
        seed: int = 0,
        workers: int = 1,
    ) -> TaskResult:
        """Run every example, then aggregate.

        Raises ``ModelError`` rather than skipping an example: a silently
        dropped item changes the denominator, which changes the score.
        Concurrency is bounded by ``workers`` and results are index-placed, so
        parallelism cannot pair a prediction with the wrong target.
        """
        items = self.examples()
        if limit is not None:
            items = items[:limit]
        if not items:
            raise ValueError("task %r has no examples" % self.name)
        scores: List[Score] = parallel_map(
            lambda ex: self.score_one(model, ex, seed=seed), items, workers=workers
        )
        values = [s.value for s in scores]
        result = TaskResult(
            task=self.name,
            model=getattr(model, "name", "unknown"),
            metric=self.metric,
            score=sum(values) / len(values),
            n=len(values),
            scores=scores,
        )
        result.extra["interval"] = summarise(values, seed=seed)
        result.extra["is_fixture"] = bool(getattr(model, "is_fixture", False))
        result.extra["citation"] = str(self.paper)
        return result

    def fixture_table(self):
        """Recorded outputs for the fixture adapter. Tasks must implement it."""
        raise NotImplementedError(
            "task %r has no fixture table; it can only run against a live model" % self.name
        )
