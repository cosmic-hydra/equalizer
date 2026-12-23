"""Graders and aggregations. Deterministic by construction.

There is no LLM judge in the default path: a judge is a second model whose
errors are not reported next to the score it produced. Where a paper uses an
LLM judge, the task documents that it is out of scope rather than silently
approximating it.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, List, Optional, Sequence, Tuple

from .types import first_number, normalise_answer


def exact_match(prediction: str, target: str) -> bool:
    return normalise_answer(prediction) == normalise_answer(target)


def numeric_match(prediction: str, target: str) -> bool:
    """Compare the final numeric literal. Falls back to exact match."""
    p = first_number(prediction)
    t = first_number(target)
    if p is None or t is None:
        return exact_match(prediction, target)
    try:
        return abs(float(p) - float(t)) <= 1e-9
    except ValueError:
        return p == t


def contains_match(prediction: str, target: str) -> bool:
    """Reference answer appears as a token-bounded phrase.

    Token-bounded on purpose: ``"paris"`` in ``"parisian"`` is not a hit, and
    unbounded substring matching is how retrieval evals quietly inflate.
    """
    p = normalise_answer(prediction)
    t = normalise_answer(target)
    if not t:
        return False
    start = 0
    while True:
        idx = p.find(t, start)
        if idx == -1:
            return False
        before_ok = idx == 0 or not p[idx - 1].isalnum()
        end = idx + len(t)
        after_ok = end == len(p) or not p[end].isalnum()
        if before_ok and after_ok:
            return True
        start = idx + 1


def accuracy(flags: Iterable[bool]) -> float:
    flags = list(flags)
    if not flags:
        raise ValueError("accuracy of empty sequence")
    return sum(1 for f in flags if f) / len(flags)


def majority_vote(samples: Sequence[str]) -> Tuple[str, int, int]:
    """Deterministic majority vote over reasoning paths.

    Returns ``(winner, votes_for_winner, n_distinct)``. Ties break toward the
    candidate whose *first* occurrence came earliest, which is stable across
    runs — a random tie-break would make a re-run disagree with its own report.
    """
    if not samples:
        return ("", 0, 0)
    keys = [normalise_answer(s) for s in samples]
    counts = Counter(keys)
    first_seen = {}
    for i, key in enumerate(keys):
        first_seen.setdefault(key, i)
    winner = max(counts, key=lambda k: (counts[k], -first_seen[k]))
    return (winner, counts[winner], len(counts))


def vote_accuracy(samples_per_example: Sequence[Sequence[str]], targets: Sequence[str]) -> List[bool]:
    """Per-example correctness after marginalising over sampled paths."""
    out = []
    for samples, target in zip(samples_per_example, targets):
        winner, _, _ = majority_vote(samples)
        out.append(exact_match(winner, target))
    return out


def unigram_f1(prediction: str, target: str) -> float:
    """Token-level F1, the SQuAD/HotpotQA-style overlap metric.

    Kept for reading comprehension tasks where exact match is too brittle.
    """
    from .types import normalise_answer as _n

    p_tokens = _n(prediction).split()
    t_tokens = _n(target).split()
    if not p_tokens or not t_tokens:
        return 0.0
    common = Counter(p_tokens) & Counter(t_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(p_tokens)
    recall = overlap / len(t_tokens)
    return 2 * precision * recall / (precision + recall)


def position_buckets(n_positions: int) -> dict:
    """Split a document-position axis into first / middle / last thirds."""
    if n_positions < 3:
        raise ValueError("need at least 3 positions")
    third = n_positions // 3
    return {
        "first": list(range(0, third)),
        "middle": list(range(third, n_positions - third)),
        "last": list(range(n_positions - third, n_positions)),
    }
