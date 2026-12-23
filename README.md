# Equaliser

**Parasource's frontier evaluation harness.** Equaliser runs published research
methods as reproducible, statistically reported evaluations. Each task is a
paper: its prompt, its grader, its metric, and an explicit statement of what the
implementation leaves out.

It depends on nothing outside the Python standard library and needs no network
access to run.

```
$ equaliser list

task                items   paper
cot-reasoning       8       Chain-of-Thought Prompting Elicits Reasoning in Large Language Models
self-consistency    6       Self-Consistency Improves Chain of Thought Reasoning in Language Models
pass-at-k           4       Evaluating Large Language Models Trained on Code
lost-in-the-middle  30      Lost in the Middle: How Language Models Use Long Contexts
self-refine         6       Self-Refine: Iterative Refinement with Self-Feedback
react-tool-use      6       ReAct: Synergizing Reasoning and Acting in Language Models

6 tasks
```

## Quickstart

No dependencies beyond Python 3.9+. No network.

```sh
git clone https://github.com/cosmic-hydra/equaliser
cd equaliser

PYTHONPATH=src python3 -m equaliser.cli list
PYTHONPATH=src python3 -m equaliser.cli run --model fixture --out reports
PYTHONPATH=src python3 -m equaliser.cli verify reports/<stamp>-fixture.json
```

`verify` replays a fixture report and fails if any score moves. It is the check
that makes the reports worth trusting: a report that cannot be replayed is a
rumour.

To measure a real model, point it at any OpenAI-compatible endpoint:

```sh
export EQUALISER_API_KEY=...
PYTHONPATH=src python3 -m equaliser.cli run \
  --model <model-name> \
  --endpoint https://api.example.com/v1/chat/completions \
  --workers 16 \
  --trace reports/trace.jsonl \
  --contamination /path/to/reference-corpus.txt \
  --out reports
```

Compare two models, item for item:

```sh
equaliser compare reports/baseline.json reports/challenger.json \
  --label-a baseline --label-b challenger --out reports/compare.json
```

Inspect or drop the response cache:

```sh
equaliser cache info
equaliser cache clear
```

## What is actually enforced

Most of these are cheap to skip, which is why published tables skip them.

| property | how it is enforced |
|---|---|
| an interval on every score | seeded percentile bootstrap, plus `n` and the **minimum detectable effect** |
| paired comparisons | paired bootstrap on the per-item delta, and exact McNemar |
| no manufactured wins | **Holm-Bonferroni** across tasks when comparing two models |
| determinism | every grader is a pure function; no LLM judge in any default path |
| concurrency that cannot lie | index-placed `parallel_map`; `--workers 1` and `--workers 32` produce identical scores |
| resumable, idempotent runs | content-addressed response cache keyed on model+prompt+n+temp+stop+seed |
| provider failures | bounded retries with seeded exponential backoff; a `ModelError` is retried, a bug is not |
| error analysis | `--trace` writes one JSONL line per generation: prompt, samples, latency, cache hit |
| calibration | ECE, MCE and Brier with a reliability table — wired to self-consistency's vote margin |
| contamination | n-gram overlap against a corpus you supply, with short items reported *undecidable*, not clean |
| provenance | manifest with commit, platform, seed, config hash, execution and cache statistics |
| replay | `equaliser verify` re-runs a report and fails if any score moves |
| extensibility | a new benchmark is a JSON spec plus JSONL — no core change, no arbitrary grader |

## Read this before quoting a number

The default `fixture` adapter **replays recorded outputs**. It does not answer
questions. A fixture score proves the harness, the graders and the statistics
execute end to end. It says nothing about any model, and every report it
produces carries that warning in the artifact itself.

What the harness gives you regardless of adapter:

- a seeded bootstrap 95% interval on every headline score, and `n` next to it
- paired exact McNemar tests wherever a paper compares two conditions on the
  same items, because unpaired comparisons overstate significance
- the paper's own citation in the report, not just in the source
- a manifest with commit, Python, platform, seed, config hash and the exact
  command, so a run can be reproduced or refuted
- no LLM judge anywhere in the default path

Each task module states what it does not implement. That is deliberate: the
deviations are the part a reader needs in order to judge the number.

## Layout

```
src/equaliser/
  stats.py        pass@k, Wilson, bootstrap, paired inference, Holm, power
  metrics.py      deterministic graders; no model in the loop
  calibration.py  ECE, MCE, Brier, reliability tables
  contamination.py n-gram overlap against a reference corpus
  cache.py        content-addressed response cache
  execution.py    retries, tracing, bounded parallel map
  compare.py      paired multi-model comparison with multiplicity control
  data.py         spec-driven benchmarks (JSON spec + JSONL)
  models.py       fixture and OpenAI-compatible adapters
  tasks/          one module per paper
  runner.py       orchestration and the reproducibility manifest
  report.py       markdown and JSON rendering
  cli.py          list / run / verify / compare / cache
tests/            146 tests; pass@k checked against exact combinatorics
docs/equaliser/   methodology and per-paper implementation notes
examples/         a committed fixture report, replayable with `equaliser verify`
```

## Methodology and papers

- [`docs/equaliser/methodology.md`](docs/equaliser/methodology.md) — what makes
  a number reportable here.
- [`docs/equaliser/papers.md`](docs/equaliser/papers.md) — every paper, what is
  implemented, what is deliberately missing.

## Licence

Apache-2.0. See [`LICENSE`](LICENSE).

