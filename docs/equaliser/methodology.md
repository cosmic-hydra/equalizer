# Methodology

What makes a number from Equaliser reportable, and what does not.

## 1. The score is never alone

Every headline number ships with `n` and a 95% interval. On these fixture sizes
the intervals are wide, and that is the honest presentation: an 8-item
evaluation cannot distinguish 0.75 from 0.50 with any confidence, and a report
that prints only `0.75` invites exactly that misreading.

The interval is a seeded percentile bootstrap over per-item scores
(`stats.bootstrap_ci`, 10,000 resamples). Seeded, because two runs of the same
configuration must produce byte-identical intervals — an interval that moves
between runs is not an interval, it is noise being reported as precision.

Wilson score intervals are available (`stats.wilson_interval`) for binomial
proportions, where the normal approximation misbehaves near 0 and 1.

## 2. Comparisons are paired, and tested

Wherever a paper compares two conditions on the same items — direct answering
versus chain of thought, greedy versus self-consistency — the report includes an
exact McNemar test on the discordant pairs. Comparing two accuracies as if they
came from independent samples overstates significance, because the same items
appear in both conditions.

The report prints the discordant counts `b` and `c` alongside the p-value, so a
reader can recompute the test by hand.

## 3. Graders are deterministic, and there is no model judge

Every grader in `metrics.py` is a pure function of the prediction and the
target: normalised exact match, numeric match on the final literal, token-bounded
containment, token F1, deterministic majority vote.

No default task calls a model to grade. A judge is a second model whose error
rate is measured nowhere and reported nowhere, sitting between the subject and
its score. Where a paper's published protocol uses one, the task says so in its
"what is not implemented" section rather than substituting a quiet approximation.

## 4. Aggregation cannot lose items

`Task.evaluate` raises on a missing model output instead of skipping the item. A
silently dropped item changes the denominator, and a changed denominator is a
changed score that no one asked for.

Ties in majority voting break toward the candidate whose first occurrence came
earliest. Deterministic, and stated, because a random tie-break makes the
harness disagree with its own previous report.

## 5. Provenance

Every run writes a manifest: commit SHA, Python version, platform, seed, item
limit, the exact command, timestamps, and a `config_hash` over the
configuration. Two reports can be compared without trusting the prose around
them.

`equaliser verify <report.json>` replays a fixture report and exits non-zero if
any score moves or the config hash differs. This is the strongest claim the
harness makes about itself, and it is a check anyone can run.

## 6. Fixture versus measurement

The `fixture` adapter replays recorded outputs. It is not a model. A fixture run
validates:

- the task loads and its examples are consistent
- the prompt renders
- the grader parses what it is given
- the aggregation and intervals compute

It validates **nothing** about model capability. The report artifact carries that
warning itself, and `Manifest.is_fixture` is in the JSON, so a number cannot be
lifted out of the report without the caveat travelling with it.

A real measurement requires an adapter that actually generates
(`OpenAICompatibleModel`) and a key. Nothing else about the pipeline changes,
which is the point: the fixture exercises the same code path.

## 7. What is deliberately not claimed

- No leaderboard. These fixtures are too small to rank models, and a ranking on
  them would be noise with a table around it.
- No claim of bit-identical reproduction against the original papers. Each task
  states its deviations (reduced exemplars, synthetic items, folded feedback
  steps).
- No pass@k over executed code. Grading generated code by running it needs a
  real sandbox; a bare subprocess is not one, so that is out of scope rather
  than silently unsafe. See `tasks/passk.py`.
- No contamination analysis. Any published benchmark may be in a model's
  training data; Equaliser does not attempt to detect that, and does not imply
  otherwise.

## 8. Execution is part of the result

A harness that cannot finish a 10,000-item run is a demo. Three mechanisms, and
the reason each one is not optional:

**A content-addressed cache.** Every generation is keyed by a SHA-256 over
model identity, prompt, sample count, temperature, stop sequences and seed.
An interrupted run resumes; a replayed report costs nothing; and the key cannot
silently collide because `id()`, wall-clock time and `hash()` are all excluded.
The key includes every field that changes the output, and nothing else.

**Bounded retries.** Only `ModelError` is retried — a provider hiccup, not a
scoring bug. Backoff is exponential, capped, and *seeded*, so a re-run of a
flaky endpoint follows the same schedule instead of synchronising a thundering
herd. Exhausting the retries raises; it never returns a partial score.

**Index-placed parallelism.** `parallel_map` writes each result back to the
index of its input. Concurrency therefore cannot reorder scores relative to
examples — the failure mode that silently pairs a prediction with the wrong
target and produces a plausible, wrong number. `--workers 1` runs inline with
no thread machinery, and the test suite asserts the two paths agree exactly.

## 9. Power, not just significance

Every report prints the **minimum detectable effect** at its own item count:
the smallest accuracy difference it could resolve at 80% power. On the shipped
fixtures that number is 0.36–0.99, which is the honest headline — those sets
cannot rank models, and the report says so in the same table as the scores.

A significance test on an underpowered comparison is not a finding, and an
interval is the only thing that shows it. `required_n()` answers the planning
question: how many items a 5-point difference would need.

## 10. Comparing two models

`equaliser compare` aligns by `example_id`, never by position. It then reports,
per task:

- the paired bootstrap interval on the difference (items shared, correlation
  preserved)
- the discordant counts and exact McNemar p-value
- the **Holm-Bonferroni adjusted** p-value across all compared tasks, and
  whether the difference survives it

Six tasks at alpha=0.05 gives roughly a 26% chance of at least one spurious
win. The correction is the difference between "won 4 of 6" as a headline and as
a claim.

A comparison refuses to run when the two reports share no task, or when a task
shares no example ids. An incomparable pair is an error, not a table.

## 11. Calibration

Accuracy says how often a model is right. Calibration says whether it knew.
`calibration.py` implements ECE, MCE and Brier score with a reliability table,
following Guo et al. (2017).

It is wired to self-consistency, because the vote margin is a confidence the
model actually produced rather than one we imposed: if 5 of 5 sampled paths
agree, that is a confidence of 1.0, and the report compares it against whether
the answer was in fact right. On the shipped fixture ECE is 0.067 and the model
is overconfident — both recomputed by hand in `tests/test_calibration.py`.

No task fabricates a confidence it cannot derive. A task with no honest
confidence produces no calibration block.

## 12. Contamination

`--contamination <corpus>` measures verbatim n-gram overlap between each
evaluation item and a reference corpus, defaulting to 13-grams per Brown et al.
(2020). Items shorter than `n` are reported **undecidable**, not clear —
absence of n-grams is not absence of leakage.

The report states the limit next to the number: this catches verbatim reuse. It
does not catch paraphrase, translation, or a model that memorised the answer
without the question. A zero here is not a clean bill of health.

## 13. Extending without weakening

A benchmark can be added with a JSON spec and a JSONL file — no Python change.
Grader selection is a closed list (`exact`, `numeric`): a data file may not name
an arbitrary function or a model judge, because data is input and input must not
decide how it is scored.
