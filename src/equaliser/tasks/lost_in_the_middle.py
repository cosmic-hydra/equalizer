"""Lost in the Middle — Liu et al. (2024).

Paper: "Lost in the Middle: How Language Models Use Long Contexts", TACL 2024.
arXiv:2307.03172.

What is implemented: the paper's positional probe. The gold document is the
same document in every condition; only its index in a fixed 10-document context
changes. Accuracy is then reported per position and per third (first/middle/
last), plus the U-shape statistic

    gap = mean(first, last) - mean(middle)

which is the paper's finding compressed to one number. A model that ignores
position has gap 0; the paper's models show a large positive gap.

What is not: the paper sweeps up to 20 retrieved documents and several QA
datasets. This task uses 10 documents and three synthetic fact questions, so it
measures positional sensitivity of the fixture, not of a frontier model.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from ..metrics import numeric_match, position_buckets
from ..execution import parallel_map
from ..stats import summarise
from ..types import Citation, Example, Score, TaskResult
from .base import Task

N_POSITIONS = 10
N_QUESTIONS = 3

_GOLD: Dict[str, tuple] = {
    "q1": ("The Kestrel-3 rover has a payload capacity of 42 kilograms.", "What is the payload capacity of the Kestrel-3 rover, in kilograms?", "42"),
    "q2": ("The Halden dam was completed in 1961.", "In what year was the Halden dam completed?", "1961"),
    "q3": ("The vesh alloy melts at 812 degrees Celsius.", "At what temperature does vesh alloy melt, in degrees Celsius?", "812"),
}

_DISTRACTORS: List[str] = [
    "The Orrin telescope has a primary mirror 7.4 metres across.",
    "The Tarn canal opened to traffic in 1888.",
    "Brusc reports a municipal budget of 240 million credits.",
    "The Corvel review board meets on the ninth of each month.",
    "The Zelmar observatory sits 2,900 metres above sea level.",
    "The Ardine ferry carries 96 passengers per crossing.",
    "The Halvor foundry produces 3,300 tonnes of castings a year.",
    "The Ostrava rail line runs for 61 kilometres.",
    "The Vantor spaceport handles 14 departures a day.",
]

# Which (question, position) pairs the fixture answers correctly. The shape is
# deliberately U-like, matching the paper's finding: edges easy, middle hard.
_CORRECT: Dict[str, set] = {
    "q1": {0, 1, 2, 3, 4, 5, 6, 7, 8, 9},   # q1 survives everywhere
    "q2": {0, 1, 2, 7, 8, 9},
    "q3": {0, 1, 2, 7, 8, 9},
}

_WRONG = {"q1": "24", "q2": "1974", "q3": "640"}


def _context(question: str, position: int) -> List[str]:
    gold = _GOLD[question][0]
    docs = list(_DISTRACTORS)
    docs.insert(position, gold)
    return docs


class LostInTheMiddleTask(Task):
    name = "lost-in-the-middle"
    paper = Citation(
        title="Lost in the Middle: How Language Models Use Long Contexts",
        authors="Liu, Lin, Hewitt, Paranjape, Bevilacqua, Petroni, Liang",
        year=2024,
        venue="TACL 2024",
        url="https://arxiv.org/abs/2307.03172",
    )
    metric = "accuracy by gold-document position; U-shape gap = edges - middle"
    description = "Same gold document moved across 10 context positions."
    requires_samples = 1

    def examples(self) -> List[Example]:
        out = []
        for question in ("q1", "q2", "q3"):
            _, qtext, target = _GOLD[question]
            for position in range(N_POSITIONS):
                out.append(
                    Example(
                        id="%s-p%d" % (question, position),
                        input=qtext,
                        target=target,
                        meta={"question": question, "position": position, "docs": _context(question, position)},
                    )
                )
        return out

    def prompt(self, example: Example) -> str:
        docs = example.meta["docs"]
        numbered = "\n".join("[%d] %s" % (i + 1, d) for i, d in enumerate(docs))
        return (
            "Read the documents below and answer the question.\n"
            "Answer with the value only.\n\n%s\n\nQuestion: %s\nAnswer:" % (numbered, example.input)
        )

    def grade(self, example: Example, samples: Sequence[str]) -> Score:
        correct = numeric_match(samples[0], example.target)
        return Score(
            example_id=example.id,
            value=1.0 if correct else 0.0,
            passed=correct,
            detail={"position": example.meta["position"], "question": example.meta["question"], "prediction": samples[0]},
        )

    def evaluate(self, model, limit=None, seed: int = 0, workers: int = 1) -> TaskResult:
        result = super().evaluate(model, limit=limit, seed=seed, workers=workers)
        by_position: Dict[int, List[float]] = {p: [] for p in range(N_POSITIONS)}
        for s in result.scores:
            by_position[s.detail["position"]].append(s.value)
        curve = []
        for p in range(N_POSITIONS):
            vals = by_position[p]
            curve.append({"position": p, "n": len(vals), "accuracy": sum(vals) / len(vals) if vals else 0.0})
        buckets = position_buckets(N_POSITIONS)
        bucket_means = {}
        for name, positions in buckets.items():
            vals = [v for p in positions for v in by_position[p]]
            bucket_means[name] = sum(vals) / len(vals) if vals else 0.0
        gap = (bucket_means["first"] + bucket_means["last"]) / 2.0 - bucket_means["middle"]
        result.extra.update(
            {
                "curve": curve,
                "buckets": {"first": buckets["first"], "middle": buckets["middle"], "last": buckets["last"]},
                "bucket_accuracy": bucket_means,
                "u_shape_gap": gap,
                "n_positions": N_POSITIONS,
                "interval": summarise([s.value for s in result.scores], seed=seed),
                "note": "10 documents, 3 synthetic fact questions; the gap measures positional sensitivity of this fixture.",
            }
        )
        return result

    def fixture_table(self):
        table = {}
        for question in ("q1", "q2", "q3"):
            for position in range(N_POSITIONS):
                ex_id = "%s-p%d" % (question, position)
                answer = _GOLD[question][2] if position in _CORRECT[question] else _WRONG[question]
                table[(self.name, "", ex_id)] = ["The answer is %s." % answer]
        return table
