"""Contamination probing by n-gram overlap.

A benchmark score is only interesting if the benchmark was not in the training
data. Nobody outside a lab can prove a negative, but a harness can refuse to be
silent: this module measures how much of each evaluation item appears verbatim
in a reference corpus you supply (a pretraining dump, a scraped crawl, a
suspected leak), and reports the overlap.

The default n is 13 words, following the contamination analysis in Brown et al.
(2020), "Language Models are Few-Shot Learners" (arXiv:2005.14165), which used
13-grams because shorter spans match by coincidence in natural text.

This detects *verbatim* reuse. It cannot detect paraphrase, translation, or a
model that memorised the answer without the question. A zero here is not a
clean bill of health, and the report says so.
"""

from __future__ import annotations

import re
from typing import Dict, Iterable, List, Sequence, Set, Tuple

DEFAULT_N = 13
_WORD_RE = re.compile(r"\w+", re.UNICODE)


def _tokens(text: str) -> List[str]:
    return _WORD_RE.findall((text or "").lower())


def ngram_set(text: str, n: int = DEFAULT_N) -> Set[Tuple[str, ...]]:
    """Every word n-gram in ``text``, as tuples. Empty when too short."""
    if n < 1:
        raise ValueError("n must be >= 1")
    words = _tokens(text)
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def overlap_fraction(item: str, reference_ngrams: Set[Tuple[str, ...]], n: int = DEFAULT_N) -> float:
    """Share of the item's n-grams present in the reference corpus."""
    grams = ngram_set(item, n)
    if not grams:
        return 0.0
    return len(grams & reference_ngrams) / len(grams)


def contamination_scan(
    items: Sequence[Tuple[str, str]],
    reference_text: str,
    n: int = DEFAULT_N,
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Score every item against a reference corpus.

    ``items`` is ``(example_id, text)``. An item is *flagged* when at least
    ``threshold`` of its n-grams appear in the reference.

    ``n`` above the length of the shortest item yields zero n-grams, which is
    reported as ``undecidable`` rather than clean — silence is not evidence.
    """
    if n < 1:
        raise ValueError("n must be >= 1")
    if not 0.0 < threshold <= 1.0:
        raise ValueError("threshold must be in (0, 1]")
    reference = ngram_set(reference_text, n)
    rows: List[Dict[str, object]] = []
    flagged = 0
    undecidable = 0
    for example_id, text in items:
        grams = ngram_set(text, n)
        if not grams:
            undecidable += 1
            rows.append({"example_id": example_id, "n_grams": 0, "overlap": 0.0, "status": "undecidable"})
            continue
        fraction = len(grams & reference) / len(grams)
        is_flagged = fraction >= threshold
        flagged += 1 if is_flagged else 0
        rows.append(
            {
                "example_id": example_id,
                "n_grams": len(grams),
                "overlap": fraction,
                "status": "flagged" if is_flagged else "clear",
            }
        )
    decidable = len(rows) - undecidable
    return {
        "n": n,
        "threshold": threshold,
        "items": len(rows),
        "decidable": decidable,
        "undecidable": undecidable,
        "flagged": flagged,
        "contamination_rate": (flagged / decidable) if decidable else 0.0,
        "reference_ngrams": len(reference),
        "rows": rows,
        "caveat": "verbatim n-gram overlap only; paraphrased or translated leakage is invisible here",
    }
