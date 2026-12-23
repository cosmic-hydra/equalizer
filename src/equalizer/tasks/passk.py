"""pass@k — Chen et al. (2021), the HumanEval estimator.

Paper: "Evaluating Large Language Models Trained on Code", arXiv:2107.03374.

What is implemented: Eq. 1, the unbiased estimator

    pass@k = 1 - C(n-c, k) / C(n, k)

computed with the numerically stable product form, aggregated as the mean over
problems. ``equalizer.tasks.passk`` also exposes per-problem n and c so anyone
can recompute the aggregate by hand.

Deliberate deviation, stated rather than hidden: HumanEval grades by executing
generated Python against unit tests. Equalizer does **not** execute model
output. Running untrusted generated code needs a real sandbox (a separate
process with dropped privileges, a filesystem jail and a wall clock), and
pretending a bare ``subprocess`` call is one would be worse than not doing it.
So this task grades verifiable numeric answers instead, which leaves the
estimator — the part the paper is cited for — exercised exactly.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from ..metrics import numeric_match
from ..execution import parallel_map
from ..stats import pass_at_k
from ..types import Citation, Example, Score, TaskResult
from .base import Task

_ITEMS: List[Tuple[str, str, str]] = [
    ("pk-1", "A train travels at 60 km/h for 2 hours. How far does it travel?", "120"),
    ("pk-2", "A rectangle is 9 cm long and 5 cm wide. What is its area?", "45"),
    ("pk-3", "What is 8 + 9?", "17"),
    ("pk-4", "A dozen eggs costs $4. How much do 22 eggs cost?", "88"),
]

_ANSWERS: Dict[str, List[str]] = {
    # c = 10 of 10
    "pk-1": ["120"] * 10,
    # c = 5 of 10
    "pk-2": ["45", "45", "45", "45", "45", "54", "40", "95", "450", "4.5"],
    # c = 2 of 10
    "pk-3": ["17", "17", "16", "18", "89", "98", "71", "15", "19", "170"],
    # c = 0 of 10
    "pk-4": ["66", "48", "58", "92", "84", "44", "62", "26", "96", "128"],
}

KS = (1, 5, 10)


class PassAtKTask(Task):
    name = "pass-at-k"
    paper = Citation(
        title="Evaluating Large Language Models Trained on Code",
        authors="Chen, Tworek, Jun, Yuan, Pinto, Kaplan, Edwards, Burda, Joseph, Brockman, et al.",
        year=2021,
        url="https://arxiv.org/abs/2107.03374",
    )
    metric = "pass@k (unbiased estimator, mean over problems)"
    description = "Unbiased pass@k over n samples per problem; k in {1, 5, 10}."
    requires_samples = 10
    temperature = 0.8

    def examples(self) -> List[Example]:
        return [Example(id=i, input=q, target=a) for i, q, a in _ITEMS]

    def prompt(self, example: Example) -> str:
        return "Solve the problem. Give only the final number.\n\nProblem: %s\nAnswer:" % example.input

    def grade(self, example: Example, samples: Sequence[str]) -> Score:
        flags = [numeric_match(s, example.target) for s in samples]
        return Score(
            example_id=example.id,
            value=sum(1 for f in flags if f) / len(flags),
            passed=any(flags),
            detail={"n": len(flags), "c": sum(1 for f in flags if f), "target": example.target},
        )

    def evaluate(self, model, limit=None, seed: int = 0, workers: int = 1) -> TaskResult:
        result = super().evaluate(model, limit=limit, seed=seed, workers=workers)
        per_problem = [
            {"example_id": s.example_id, "n": s.detail["n"], "c": s.detail["c"]} for s in result.scores
        ]
        curve = {}
        for k in KS:
            values = [pass_at_k(p["n"], p["c"], k) for p in per_problem]
            curve["pass@%d" % k] = sum(values) / len(values)
        result.metric = self.metric
        result.score = curve["pass@1"]
        result.extra.update(
            {
                "curve": curve,
                "per_problem": per_problem,
                "ks": list(KS),
                "estimator": "1 - C(n-c,k)/C(n,k), product form",
                "grades_by_execution": False,
                "note": "Numeric answers, not HumanEval code execution; see module docstring.",
            }
        )
        return result

    def fixture_table(self):
        return {(self.name, "", i): list(a) for i, a in _ANSWERS.items()}
