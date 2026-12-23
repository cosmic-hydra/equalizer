"""Chain-of-thought prompting — Wei et al. (2022).

Paper: "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
NeurIPS 2022. arXiv:2201.11903.

What is implemented: the paper's central comparison. The same items are asked
twice, once with a direct answer and once with rationale-before-answer
exemplars, and both conditions are graded by the same numeric grader. The delta
is reported with an exact McNemar test on the paired outcomes, because the two
conditions answer the *same* items and an unpaired test would overstate it.

What is not: 8-shot exemplars are reduced to one exemplar per condition, and
GSM8K's 1,319-item test split is replaced by an 8-item fixture. Both are
declared in the report; neither changes the definition of the metric.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from ..execution import parallel_map
from ..metrics import numeric_match
from ..stats import mcnemar_exact, summarise
from ..types import Citation, Example, Score, TaskResult
from .base import Task

STANDARD_EXEMPLAR = (
    "Q: A jug holds 3 litres. Two jugs are filled. How many litres in total?\n"
    "A: The answer is 6."
)

COT_EXEMPLAR = (
    "Q: A jug holds 3 litres. Two jugs are filled. How many litres in total?\n"
    "A: Each jug holds 3 litres, and there are 2 jugs, so 3 x 2 = 6 litres.\n"
    "The answer is 6."
)

_ITEMS: List[Tuple[str, str, str]] = [
    ("cot-1", "Natalia sold clips to 48 friends in April, and then she sold half as many clips in May. How many clips did Natalia sell altogether in April and May?", "72"),
    ("cot-2", "Weng earns $12 an hour for babysitting. Yesterday she did 50 minutes of babysitting. How much did she earn?", "10"),
    ("cot-3", "Betty is saving for a $100 wallet. She has half the money. Her parents give her $15 and her grandparents give twice as much as her parents. How much more does she need?", "5"),
    ("cot-4", "Julie is reading a 120-page book. Yesterday she read 12 pages and today she read twice as many as yesterday. If she reads half the remaining pages tomorrow, how many pages is that?", "42"),
    ("cot-5", "James writes a 3-page letter to 2 friends twice a week. How many pages does he write a year?", "624"),
    ("cot-6", "Mark planted yellow, purple and green flowers. Ten are yellow, there are 80% more purple than yellow, and 25% as many green as yellow and purple combined. How many flowers in total?", "35"),
    ("cot-7", "Albert buys 4 horses and 9 cows for $13,400. Each horse costs $1,850. How much does each cow cost?", "600"),
    ("cot-8", "Tina earns $18.00 an hour. Over 8 hours in a shift she is paid 1.5x her hourly rate. What does she make for a 10-hour shift?", "198"),
]

# Recorded outputs. Condition "standard" answers directly; "cot" reasons first.
_STANDARD: Dict[str, str] = {
    "cot-1": "72",
    "cot-2": "600",
    "cot-3": "20",
    "cot-4": "42",
    "cot-5": "312",
    "cot-6": "28",
    "cot-7": "1850",
    "cot-8": "198",
}

_COT: Dict[str, str] = {
    "cot-1": "48 in April, half of 48 is 24 in May, so 48 + 24 = 72.\nThe answer is 72.",
    "cot-2": "50 minutes is 5/6 of an hour, and 12 x 5/6 = 10.\nThe answer is 10.",
    "cot-3": "She has 50, plus 15 is 65, plus 30 is 95, so she needs 5 more.\nThe answer is 20.",
    "cot-4": "12 today, twice yesterday is 24, so 36 read, 84 left, half is 42.\nThe answer is 42.",
    "cot-5": "3 pages x 2 friends = 6 pages, twice a week = 12, x 52 weeks = 624.\nThe answer is 624.",
    "cot-6": "10 yellow, purple is 18, together 28, green is 7, total 45.\nThe answer is 28.",
    "cot-7": "4 horses cost 7400, so cows cost 6000, and 6000 / 9 = 600.\nThe answer is 600.",
    "cot-8": "8 hours at 18 is 144, 2 overtime hours at 27 is 54, total 198.\nThe answer is 198.",
}


class ChainOfThoughtTask(Task):
    name = "cot-reasoning"
    paper = Citation(
        title="Chain-of-Thought Prompting Elicits Reasoning in Large Language Models",
        authors="Wei, Wang, Schuurmans, Bosma, Ichter, Xia, Chi, Le, Zhou",
        year=2022,
        venue="NeurIPS 2022",
        url="https://arxiv.org/abs/2201.11903",
    )
    metric = "accuracy (numeric exact match), standard vs chain-of-thought"
    description = "Paired comparison of direct answering and rationale-before-answer prompting."
    requires_samples = 1

    def examples(self) -> List[Example]:
        return [Example(id=i, input=q, target=a) for i, q, a in _ITEMS]

    def prompt(self, example: Example, mode: str = "cot") -> str:
        exemplar = COT_EXEMPLAR if mode == "cot" else STANDARD_EXEMPLAR
        return "%s\n\nQ: %s\nA:" % (exemplar, example.input)

    def grade(self, example: Example, samples: Sequence[str]) -> Score:
        correct = numeric_match(samples[0], example.target)
        return Score(
            example_id=example.id,
            value=1.0 if correct else 0.0,
            passed=correct,
            detail={"prediction": samples[0], "target": example.target},
        )


    def evaluate(self, model, limit=None, seed: int = 0, workers: int = 1) -> TaskResult:
        items = self.examples()
        if limit is not None:
            items = items[:limit]

        def score_condition(example: Example, mode: str) -> Score:
            base = self.request_for(example, condition=mode, seed=seed or None)
            request = type(base)(
                prompt=self.prompt(example, mode=mode),
                n=1,
                temperature=self.temperature,
                seed=base.seed,
                meta=base.meta,
            )
            return self.grade(example, model.generate(request))

        per_condition: Dict[str, List[Score]] = {}
        for mode in ("standard", "cot"):
            per_condition[mode] = parallel_map(
                lambda ex: score_condition(ex, mode), items, workers=workers
            )

        cot_scores = per_condition["cot"]
        values = [s.value for s in cot_scores]
        std_values = [s.value for s in per_condition["standard"]]
        # Paired discordance for exact McNemar.
        b = sum(1 for s, c in zip(std_values, values) if s == 0 and c == 1)
        c = sum(1 for s, c in zip(std_values, values) if s == 1 and c == 0)
        result = TaskResult(
            task=self.name,
            model=getattr(model, "name", "unknown"),
            metric=self.metric,
            score=sum(values) / len(values),
            n=len(values),
            scores=cot_scores,
        )
        result.extra.update(
            {
                "is_fixture": bool(getattr(model, "is_fixture", False)),
                "citation": str(self.paper),
                "interval": summarise(values, seed=seed),
                "conditions": {
                    "standard": dict(summarise(std_values, seed=seed), metric="accuracy"),
                    "cot": dict(summarise(values, seed=seed), metric="accuracy"),
                },
                "delta_cot_minus_standard": (sum(values) - sum(std_values)) / len(values),
                "mcnemar": {
                    "standard_right_cot_wrong": c,
                    "standard_wrong_cot_right": b,
                    "p_value": mcnemar_exact(b, c),
                },
                "exemplars_per_condition": 1,
                "paper_exemplars": 8,
                "note": "Exemplars reduced from 8 to 1; the fixture is 8 GSM8K-style items, not the full test split.",
            }
        )
        return result

    def fixture_table(self):
        table = {}
        for i, _, _ in _ITEMS:
            table[(self.name, "standard", i)] = [_STANDARD[i]]
            table[(self.name, "cot", i)] = [_COT[i]]
        return table
