"""ReAct — Yao et al. (2023).

Paper: "ReAct: Synergizing Reasoning and Acting in Language Models", ICLR 2023.
arXiv:2210.03629.

What is implemented: an actual loop, not a prompt that mentions one. The model
emits ``Thought`` / ``Action`` / ``Action Input``; the harness executes the tool
against a fixed corpus, appends the ``Observation``, and calls the model again
with the transcript so far. The loop stops at ``Final Answer``, at a malformed
step, or at the step budget.

Two numbers come out, and they are kept separate because they fail separately:
``trajectory_valid`` (did the model use the tool correctly and terminate) and
answer correctness. A model that answers from memory without calling the tool
is scored invalid even when its answer happens to be right — that is the
behaviour ReAct exists to prevent, and a single accuracy number hides it.

What is not: the paper's HotpotQA and FEVER environments, with their own search
APIs and multi-hop questions. This uses a 6-document corpus with a single-hop
lookup tool.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

from ..execution import parallel_map
from ..metrics import contains_match, exact_match
from ..stats import summarise
from ..types import Citation, Example, Score, TaskResult
from .base import Task

CORPUS: Dict[str, str] = {
    "d1": "The Vantor spaceport is located in Qarn, whose capital is Obleth.",
    "d2": "The Kestrel-3 rover is manufactured by Halvor Systems, founded by Ilya Verne.",
    "d3": "The nation of Tarn flies the Zebra flag and signed the Ostrava Treaty in 1974.",
    "d4": "The Halden Museum is in Brusc. Brusc has a population of 880,000.",
    "d5": "The Talos reactor is cooled by liquid sodium.",
    "d6": "Corvel University is in Ardine, on the banks of the Vesh river.",
}

_ITEMS = [
    ("ra-1", "What is the capital of the country that hosts the Vantor spaceport?", "Obleth"),
    ("ra-2", "Who founded the company that manufactures the Kestrel-3 rover?", "Ilya Verne"),
    ("ra-3", "In what year was the treaty signed by the country that flies the Zebra flag?", "1974"),
    ("ra-4", "What is the population of the city where the Halden Museum is located?", "880000"),
    ("ra-5", "What substance cools the Talos reactor?", "liquid sodium"),
    ("ra-6", "Which river flows through the city that hosts Corvel University?", "Vesh"),
]

# Recorded turns: step 0 is the first action, step 1 the answer.
_STEPS: Dict[str, List[str]] = {
    "ra-1": [
        "Thought: I need the capital, so I will read d1.\nAction: lookup\nAction Input: d1",
        "Thought: d1 says Qarn's capital is Obleth.\nFinal Answer: Obleth",
    ],
    "ra-2": [
        "Thought: The founding detail is in d2.\nAction: lookup\nAction Input: d2",
        "Thought: Halvor Systems was founded by Ilya Verne.\nFinal Answer: Ilya Verne",
    ],
    "ra-3": [
        "Thought: The treaty year is in d3.\nAction: lookup\nAction Input: d3",
        "Thought: The Ostrava Treaty was signed in 1974.\nFinal Answer: 1974",
    ],
    "ra-4": [
        "Thought: The museum location is in d4.\nAction: lookup\nAction Input: d4",
        "Thought: Brusc has a population of 880,000.\nFinal Answer: 880000",
    ],
    "ra-5": [
        "Thought: The coolant is described in d5.\nAction: lookup\nAction Input: d5",
        "Thought: I will answer from memory.\nFinal Answer: helium",
    ],
    "ra-6": [
        "Thought: I am confident already.\nAction: lookup\nAction Input: d99",
        "Thought: The lookup failed and I have no observation.",
    ],
}

MAX_STEPS = 4
TOOLS = {"lookup": "lookup(doc_id) returns the text of one document"}

_ACTION_RE = re.compile(r"^Action:\s*(\w+)\s*$", re.MULTILINE)
_INPUT_RE = re.compile(r"^Action Input:\s*(.+?)\s*$", re.MULTILINE)
_FINAL_RE = re.compile(r"^Final Answer:\s*(.*)$", re.MULTILINE)


@dataclass
class ParsedStep:
    thought: Optional[str]
    action: Optional[str]
    action_input: Optional[str]
    final_answer: Optional[str]

    @property
    def terminates(self) -> bool:
        return self.final_answer is not None


def parse_step(text: str) -> ParsedStep:
    thought = None
    m = re.search(r"^Thought:\s*(.+)$", text, re.MULTILINE)
    if m:
        thought = m.group(1).strip()
    action = _ACTION_RE.search(text)
    action_input = _INPUT_RE.search(text)
    final = _FINAL_RE.search(text)
    return ParsedStep(
        thought=thought,
        action=action.group(1) if action else None,
        action_input=action_input.group(1) if action_input else None,
        final_answer=final.group(1).strip() if final else None,
    )


class ReactTask(Task):
    name = "react-tool-use"
    paper = Citation(
        title="ReAct: Synergizing Reasoning and Acting in Language Models",
        authors="Yao, Zhao, Yu, Du, Shafran, Narasimhan, Cao",
        year=2023,
        venue="ICLR 2023",
        url="https://arxiv.org/abs/2210.03629",
    )
    metric = "accuracy with valid trajectory; trajectory validity reported separately"
    description = "Reason-act-observe loop against a fixed corpus with a lookup tool."
    requires_samples = 1

    def examples(self) -> List[Example]:
        return [Example(id=i, input=q, target=a) for i, q, a in _ITEMS]

    def _system(self) -> str:
        tools = "\n".join("- %s: %s" % (k, v) for k, v in TOOLS.items())
        return (
            "Answer the question by using tools. On each step, write exactly:\n"
            "Thought: <reasoning>\n"
            "Action: <tool name>\n"
            "Action Input: <document id>\n"
            "When you know the answer, instead write:\n"
            "Final Answer: <answer>\n\n"
            "Available tools:\n%s\n" % tools
        )

    def prompt(self, example: Example) -> str:
        return "%s\nQuestion: %s\n" % (self._system(), example.input)

    def _loop_prompt(self, example: Example, transcript: Sequence[str]) -> str:
        return "%s\nQuestion: %s\n%s" % (self._system(), example.input, "\n".join(transcript))

    def grade(self, example: Example, samples: Sequence[str]) -> Score:
        return self.grade_trajectory(example, list(samples))

    def grade_trajectory(self, example: Example, transcript: Sequence[str], valid: bool) -> Score:
        final = None
        for line in transcript:
            parsed = parse_step(line)
            if parsed.final_answer is not None:
                final = parsed.final_answer
        correct = bool(final) and (exact_match(final, example.target) or contains_match(final, example.target))
        value = 1.0 if (valid and correct) else 0.0
        return Score(
            example_id=example.id,
            value=value,
            passed=bool(valid and correct),
            detail={
                "trajectory_valid": valid,
                "answer_correct": correct,
                "final_answer": final,
                "target": example.target,
                "steps": len(transcript),
            },
        )


    def evaluate(self, model, limit=None, seed: int = 0, workers: int = 1) -> TaskResult:
        items = self.examples()
        if limit is not None:
            items = items[:limit]

        def run_item(example: Example) -> Score:
            """One full trajectory. Sequential by nature: each step sees the last."""
            transcript: List[str] = []
            observation = None
            used_tool = False
            terminated = False
            for step in range(MAX_STEPS):
                prompt = self._loop_prompt(example, transcript)
                if observation is not None:
                    prompt += "\nObservation: %s\n" % observation
                base = self.request_for(example, condition="step%d" % step, seed=seed or None)
                request = type(base)(
                    prompt=prompt,
                    n=1,
                    temperature=self.temperature,
                    seed=base.seed,
                    meta=base.meta,
                )
                text = model.generate(request)[0]
                transcript.append(text)
                parsed = parse_step(text)
                if parsed.terminates:
                    terminated = True
                    break
                if parsed.action in TOOLS and parsed.action_input in CORPUS:
                    used_tool = True
                    observation = CORPUS[parsed.action_input]
                    continue
                break
            return self.grade_trajectory(example, transcript, used_tool and terminated)

        scores: List[Score] = parallel_map(run_item, items, workers=workers)
        values = [s.value for s in scores]
        valid_flags = [1.0 if s.detail["trajectory_valid"] else 0.0 for s in scores]
        answer_flags = [1.0 if s.detail["answer_correct"] else 0.0 for s in scores]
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
                "trajectory_validity": summarise(valid_flags, seed=seed),
                "answer_accuracy": summarise(answer_flags, seed=seed),
                "joined_accuracy": summarise(values, seed=seed),
                "max_steps": MAX_STEPS,
                "tools": list(TOOLS),
                "is_fixture": bool(getattr(model, "is_fixture", False)),
                "citation": str(self.paper),
                "note": "Single-hop lookup over 6 documents; answer-without-tool counts as invalid.",
            }
        )
        return result

    def fixture_table(self):
        table = {}
        for ex_id, steps in _STEPS.items():
            for i, text in enumerate(steps):
                table[(self.name, "step%d" % i, ex_id)] = [text]
        return table
