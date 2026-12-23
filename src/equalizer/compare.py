"""Multi-model comparison with paired inference and multiplicity control.

Two things make a comparison trustworthy and both are cheap to skip, which is
why most published tables skip them:

1. **Pair the items.** Model A and model B answered the same questions. The
   right interval is a paired bootstrap on the per-item difference, not two
   independent intervals placed side by side.
2. **Correct for the number of tasks.** Six tasks tested at alpha=0.05 gives a
   ~26% chance of at least one spurious "win". Holm-Bonferroni holds the
   family-wise error rate where a reader assumes it is.

Comparison is by ``example_id``, never by position. Two runs of the same task
that saw the items in a different order must still line up item for item;
positional alignment would silently pair a prediction with the wrong target and
report a confident difference built from noise.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from .stats import holm_bonferroni, mean, mcnemar_exact, paired_bootstrap_ci


class ComparisonError(ValueError):
    """Raised when two reports cannot be compared honestly."""


def _task_rows(report: Dict[str, Any]) -> Dict[str, Dict[str, float]]:
    rows: Dict[str, Dict[str, float]] = {}
    for result in report.get("results", []):
        per_item = {}
        for score in result.get("scores", []):
            per_item[str(score["example_id"])] = float(score["value"])
        rows[str(result["task"])] = per_item
    return rows


def compare_reports(
    report_a: Dict[str, Any],
    report_b: Dict[str, Any],
    label_a: Optional[str] = None,
    label_b: Optional[str] = None,
    iterations: int = 10_000,
    seed: int = 0,
) -> Dict[str, Any]:
    """Compare two runs task by task on the items they share."""
    rows_a = _task_rows(report_a)
    rows_b = _task_rows(report_b)
    shared = [t for t in rows_a if t in rows_b]
    if not shared:
        raise ComparisonError(
            "no task appears in both reports; nothing to compare (%s vs %s)"
            % (sorted(rows_a), sorted(rows_b))
        )
    label_a = label_a or report_a.get("manifest", {}).get("model", "A")
    label_b = label_b or report_b.get("manifest", {}).get("model", "B")

    comparison: List[Dict[str, Any]] = []
    for task in shared:
        a_items, b_items = rows_a[task], rows_b[task]
        common = sorted(set(a_items) & set(b_items))
        if not common:
            raise ComparisonError(
                "task %r shares no example ids between the two runs; "
                "they are not comparable item-for-item" % (task,)
            )
        a = [a_items[i] for i in common]
        b = [b_items[i] for i in common]
        lo, hi = paired_bootstrap_ci(a, b, iterations=iterations, seed=seed)
        b_win = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
        c_loss = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
        comparison.append(
            {
                "task": task,
                "n": len(common),
                "excluded_a": len(set(a_items) - set(common)),
                "excluded_b": len(set(b_items) - set(common)),
                "score_a": mean(a),
                "score_b": mean(b),
                "delta": mean(a) - mean(b),
                "delta_ci_low": lo,
                "delta_ci_high": hi,
                "delta_excludes_zero": (lo > 0.0) or (hi < 0.0),
                "mcnemar_b": b_win,
                "mcnemar_c": c_loss,
                "p_value": mcnemar_exact(b_win, c_loss),
            }
        )

    adjusted = holm_bonferroni([row["p_value"] for row in comparison])
    for row, p_adj in zip(comparison, adjusted):
        row["p_value_holm"] = p_adj
        row["significant_after_holm"] = p_adj < 0.05

    ranking = sorted(
        (
            {"task": row["task"], "model": label_a if row["delta"] >= 0 else label_b,
             "margin": abs(row["delta"])}
            for row in comparison
        ),
        key=lambda r: r["margin"],
        reverse=True,
    )
    wins_a = sum(1 for row in comparison if row["delta"] > 0)
    wins_b = sum(1 for row in comparison if row["delta"] < 0)
    return {
        "labels": {"a": label_a, "b": label_b},
        "tasks_compared": len(comparison),
        "wins": {label_a: wins_a, label_b: wins_b, "tie": len(comparison) - wins_a - wins_b},
        "significant_after_holm": sum(1 for row in comparison if row["significant_after_holm"]),
        "comparisons": comparison,
        "by_margin": ranking,
        "alpha": 0.05,
        "correction": "holm-bonferroni",
        "iterations": iterations,
        "seed": seed,
    }


def render_comparison(result: Dict[str, Any]) -> str:
    """Markdown table for a comparison result."""
    la, lb = result["labels"]["a"], result["labels"]["b"]
    lines = []
    lines.append("| task | n | %s | %s | delta | 95%% CI (paired) | p (Holm) | sig |" % (la, lb))
    lines.append("|---|---|---|---|---|---|---|---|")
    for row in result["comparisons"]:
        lines.append(
            "| `%s` | %d | %.3f | %.3f | %+.3f | %+.3f to %+.3f | %.4f | %s |"
            % (
                row["task"],
                row["n"],
                row["score_a"],
                row["score_b"],
                row["delta"],
                row["delta_ci_low"],
                row["delta_ci_high"],
                row["p_value_holm"],
                "yes" if row["significant_after_holm"] else "no",
            )
        )
    wins = result["wins"]
    lines.append("")
    lines.append(
        "Wins: %s %d, %s %d, tie %d. %d of %d tasks survive Holm correction at alpha=0.05."
        % (la, wins[la], lb, wins[lb], wins["tie"], result["significant_after_holm"], result["tasks_compared"])
    )
    return "\n".join(lines)
