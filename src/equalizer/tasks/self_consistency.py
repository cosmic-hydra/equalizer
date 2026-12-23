"""Self-consistency — Wang et al. (2023).

Paper: "Self-Consistency Improves Chain of Thought Reasoning in Language
Models", ICLR 2023. arXiv:2203.11171.

What is implemented: sample k reasoning paths at temperature, then marginalise
over them by majority vote and answer with the most consistent result. The
greedy chain-of-thought result is computed from the first sample of the same
run, so the comparison is paired and the report tests it with exact McNemar.

The vote is deterministic: ties break toward the candidate seen earliest, so a
re-run reproduces the same score. A randomised tie-break would make the harness
disagree with its own previous report, which is not an acceptable property for
a number that gets quoted.
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

from ..metrics import exact_match, majority_vote, numeric_match
from ..calibration import calibration_summary
from ..execution import parallel_map
from ..stats import mcnemar_exact, summarise
from ..types import Citation, Example, Score, TaskResult
from .base import Task

_ITEMS: List[Tuple[str, str, str]] = [
    ("sc-1", "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts in total?", "3"),
    ("sc-2", "Josh buys a house for $80,000, spends $50,000 on repairs, and the value rises 150%. What is his profit?", "65000"),
    ("sc-3", "If 5 machines make 5 widgets in 5 minutes, how many minutes do 100 machines need to make 100 widgets?", "5"),
    ("sc-4", "Toulouse has twice as many sheep as Charleston, who has 4 times as many as Seattle. Seattle has 20 sheep. How many sheep in total?", "260"),
    ("sc-5", "A merchant buys 10 kg of apples for $20 and sells them at $3 per kg. What is his profit?", "10"),
    ("sc-6", "Wendi feeds each of her 20 chickens 3 cups of a day. How many cups does she use per week?", "420"),
]

# Five sampled paths per item. The first is the greedy chain-of-thought answer.
_SAMPLES: Dict[str, List[str]] = {
    "sc-1": ["The answer is 3."] * 5,
    "sc-2": ["The answer is 65000."] * 5,
    "sc-3": ["The answer is 100.", "The answer is 5.", "The answer is 5.", "The answer is 5.", "The answer is 5."],
    "sc-4": ["The answer is 260."] * 5,
    "sc-5": ["The answer is 30.", "The answer is 10.", "The answer is 10.", "The answer is 10.", "The answer is 30."],
    "sc-6": ["The answer is 60.", "The answer is 60.", "The answer is 60.", "The answer is 420.", "The answer is 420."],
}


class SelfConsistencyTask(Task):
    name = "self-consistency"
    paper = Citation(
        title="Self-Consistency Improves Chain of Thought Reasoning in Language Models",
        authors="Wang, Wei, Schuurmans, Le, Chi, Narang, Chowdhery, Zhou",
        year=2023,
        venue="ICLR 2023",
        url="https://arxiv.org/abs/2203.11171",
    )
    metric = "accuracy after majority vote over k=5 sampled reasoning paths"
    description = "Marginalises over sampled reasoning paths and compares to greedy chain of thought."
    requires_samples = 5
    temperature = 0.7

    def examples(self) -> List[Example]:
        return [Example(id=i, input=q, target=a) for i, q, a in _ITEMS]

    def prompt(self, example: Example) -> str:
        return (
            "Q: A jug holds 3 litres. Two jugs are filled. How many litres in total?\n"
            "A: 3 x 2 = 6 litres.\nThe answer is 6.\n\n"
            "Q: %s\nA:" % example.input
        )

    def grade(self, example: Example, samples: Sequence[str]) -> Score:
        winner, votes, distinct = majority_vote(samples)
        correct = numeric_match(winner, example.target)
        greedy_correct = numeric_match(samples[0], example.target)
        return Score(
            example_id=example.id,
            value=1.0 if correct else 0.0,
            passed=correct,
            detail={
                "voted_answer": winner,
                "votes_for_winner": votes,
                "distinct_answers": distinct,
                "greedy_answer": samples[0],
                "greedy_correct": greedy_correct,
                "target": example.target,
            },
        )

    def evaluate(self, model, limit=None, seed: int = 0, workers: int = 1) -> TaskResult:
        result = super().evaluate(model, limit=limit, seed=seed, workers=workers)
        greedy = [1.0 if s.detail.get("greedy_correct") else 0.0 for s in result.scores]
        voted = [s.value for s in result.scores]
        b = sum(1 for g, v in zip(greedy, voted) if g == 0 and v == 1)
        c = sum(1 for g, v in zip(greedy, voted) if g == 1 and v == 0)
        # The share of sampled paths that agreed is a confidence, and it is one
        # the model actually produced rather than one we invented. Score it.
        confidences = [s.detail["votes_for_winner"] / float(self.requires_samples) for s in result.scores]
        outcomes = [1.0 if s.passed else 0.0 for s in result.scores]
        result.extra.update(
            {
                "k": self.requires_samples,
                "calibration": calibration_summary(confidences, outcomes),
                "conditions": {
                    "greedy_cot": dict(summarise(greedy, seed=seed), metric="accuracy"),
                    "self_consistency": dict(summarise(voted, seed=seed), metric="accuracy"),
                },
                "delta_self_consistency_minus_greedy": (sum(voted) - sum(greedy)) / len(voted),
                "mcnemar": {"greedy_right_sc_wrong": c, "greedy_wrong_sc_right": b, "p_value": mcnemar_exact(b, c)},
                "note": "Fixture of 6 items with 5 recorded paths each; not the paper's 8 benchmarks.",
            }
        )
        return result

    def fixture_table(self):
        return {(self.name, "", i): list(paths) for i, paths in _SAMPLES.items()}
