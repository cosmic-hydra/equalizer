# Papers implemented

Six published methods, each a runnable task. Every number below is the fixture's
value, verified in `tests/test_tasks.py` against arithmetic done by hand in the
test itself — not against the implementation's own output.

| task | paper | metric | fixture n | fixture score |
|---|---|---|---|---|
| `cot-reasoning` | Wei et al., *Chain-of-Thought Prompting*, NeurIPS 2022 | accuracy, standard vs CoT | 8 (×2 conditions) | 0.375 → 0.750 |
| `self-consistency` | Wang et al., *Self-Consistency*, ICLR 2023 | accuracy after majority vote over k=5 | 6 × 5 paths | 0.500 → 0.833 |
| `pass-at-k` | Chen et al., *Evaluating LLMs Trained on Code*, 2021 | pass@k, unbiased estimator | 4 × 10 samples | pass@1 0.425 / pass@5 0.694 / pass@10 0.750 |
| `lost-in-the-middle` | Liu et al., *Lost in the Middle*, TACL 2024 | accuracy by gold-document position | 3 × 10 positions | 0.733, U-shape gap 0.667 |
| `self-refine` | Madaan et al., *Self-Refine*, NeurIPS 2023 | accuracy per refinement round | 6 × 4 rounds | 0.333 → 0.500 → 0.667 → 0.833 |
| `react-tool-use` | Yao et al., *ReAct*, ICLR 2023 | accuracy with valid trajectory | 6 | joined 0.667; validity 0.833 |

---

## `cot-reasoning` — Wei et al. (2022)

**Implemented.** The paper's central comparison, run as a paired experiment: the
same 8 items are asked twice, once with a direct-answer exemplar and once with a
rationale-before-answer exemplar. One numeric grader scores both conditions. The
report gives both accuracies, the delta, and an exact McNemar test on the
discordant pairs.

Fixture: standard 3/8, chain-of-thought 6/8, Δ +0.375, McNemar b=3 c=0, p=0.25.
The p-value is reported as it is, which is the useful part: three discordant pairs
out of eight items is not evidence, and the report says so by showing the number.

**Not implemented.** 8-shot exemplars are reduced to 1 per condition, and GSM8K's
1,319-item test split is replaced by an 8-item fixture. The report declares both.

## `self-consistency` — Wang et al. (2023)

**Implemented.** Sample k=5 reasoning paths at temperature, marginalise by
majority vote, answer with the most consistent result. The greedy baseline is the
first path of the same run, so the comparison is paired and gets a McNemar test.

Fixture: greedy 3/6, self-consistency 5/6, McNemar b=2 c=0, p=0.5. The two items
the vote rescues (`sc-3`, `sc-5`) and the one it loses (`sc-6`, where 3 paths agree
on the wrong answer) are visible in the per-item detail, so the aggregate can be
audited rather than believed.

**Not implemented.** The paper's 8 benchmarks and its specific sampling
temperatures per dataset. The vote tie-break is deterministic and documented
(`metrics.majority_vote`); the paper does not specify one.

## `pass-at-k` — Chen et al. (2021)

**Implemented.** Eq. 1, `pass@k = 1 - C(n-c,k)/C(n,k)`, computed in the
numerically stable product form, aggregated as the mean over problems. Per-problem
`n` and `c` are exported in the report so the aggregate can be recomputed by hand.
`tests/test_stats.py` checks the product form against the exact combinatorial
definition across a grid of `n`, `c` and `k`, and `tests/test_tasks.py` re-derives
the whole curve from `(n, c)` independently.

Fixture: `(n,c)` = (10,10), (10,5), (10,2), (10,0) → pass@1 0.425, pass@5 0.694,
pass@10 0.750.

**Not implemented, deliberately.** HumanEval grades by executing generated Python
against unit tests. Equalizer does not execute model output. A correct sandbox
needs a separate process, dropped privileges, a filesystem jail and a wall clock;
a bare `subprocess.run` is not a sandbox, and shipping one behind a flag would put
arbitrary model-authored code on the operator's machine. The task therefore grades
verifiable numeric answers, which exercises the estimator exactly and the
execution path not at all.

## `lost-in-the-middle` — Liu et al. (2024)

**Implemented.** The paper's positional probe. One gold document, nine fixed
distractors, and the gold document's index swept across all 10 positions. Accuracy
is reported per position, per third (first/middle/last), and as the single U-shape
statistic `mean(first, last) - mean(middle)`.

Fixture: 22/30 correct, buckets 1.000 / 0.333 / 1.000, gap 0.667.
`tests/test_tasks.py` asserts that the nine non-gold documents are byte-identical
across positions, so position is provably the only variable.

**Not implemented.** The paper sweeps up to 20 retrieved documents over several QA
datasets. This uses 10 documents and three synthetic fact questions.

## `self-refine` — Madaan et al. (2023)

**Implemented.** Initial answer, then up to R=4 rounds where the model sees its
own previous attempt and is asked to correct it. Accuracy per round, so improvement
is a curve. Round 0 is the no-refinement baseline.

Fixture: 0.333 → 0.500 → 0.667 → 0.833, Δ +0.500.

**Not implemented.** The paper generates natural-language feedback with the model
and refines against it; here the feedback step is folded into the refine prompt.
Grading is exact match, not a model judge.

## `react-tool-use` — Yao et al. (2023)

**Implemented.** A real loop, not a prompt that mentions one. The model emits
`Thought` / `Action` / `Action Input`; the harness executes the tool against a
fixed corpus, appends the `Observation`, and re-prompts with the transcript. The
loop ends at `Final Answer`, at a malformed step, or at the step budget (4).

Trajectory validity and answer correctness are reported **separately**, because
they fail separately. A model that answers from memory without calling the tool
is scored invalid even when the answer is right — a single accuracy number hides
exactly the behaviour ReAct exists to prevent.

Fixture: joined 4/6, trajectory validity 5/6, answer accuracy 4/6. `ra-5` used the
tool correctly and answered wrong; `ra-6` hallucinated `d99`, never terminated, and
is invalid rather than merely wrong.

**Not implemented.** The paper's HotpotQA and FEVER environments with their own
search APIs and multi-hop questions. This is a 6-document single-hop lookup.

---

## Adding a seventh paper

1. One module under `src/equalizer/tasks/`, exporting a `Task` subclass.
2. Set `paper` to a `Citation`. The registry rejects a task without one.
3. Implement `examples()`, `prompt()`, `grade()`, and `fixture_table()`.
4. Own the aggregation if the paper's aggregate is not a mean of per-item scores —
   override `evaluate`. pass@k, the position curve and the refine curve all do.
5. Add the hand-computed expected numbers to `tests/test_tasks.py`, and assert the
   prompt does not depend on the target (`test_prompts_are_independent_of_the_target`).
6. Add a row above, including what you did not implement.
