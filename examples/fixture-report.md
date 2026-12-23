# Equalizer report

**Model:** `fixture` · **Tasks:** 6 · **Config hash:** `6edc3d627baa2c03` · **Commit:** `8044ede48443`

> **FIXTURE RUN — NOT A MODEL RESULT.**
> The model adapter here replays recorded outputs. These numbers prove the harness,
> the graders and the statistics execute end to end. They say nothing about any
> model's capability. Run with `--model <name> --endpoint <url>` for a real measurement.


| task | n | score | 95% CI | MDE | paper |
|---|---|---|---|---|---|
| `cot-reasoning` | 8 | 0.750 | 0.375–1.000 | 0.700 | Wei et al. (2022) |
| `lost-in-the-middle` | 30 | 0.733 | 0.567–0.900 | 0.362 | Liu et al. (2024) |
| `pass-at-k` | 4 | 0.425 | 0.100–0.800 | 0.991 | Chen et al. (2021) |
| `react-tool-use` | 6 | 0.667 | 0.333–1.000 | 0.809 | Yao et al. (2023) |
| `self-consistency` | 6 | 0.833 | 0.500–1.000 | 0.809 | Wang et al. (2023) |
| `self-refine` | 6 | 0.833 | 0.500–1.000 | 0.809 | Madaan et al. (2023) |

Intervals are seeded percentile bootstrap (10,000 resamples) over per-item scores.
MDE is the smallest difference this item count could detect at 80% power; a gap below it is not a finding.

## Task detail

### `cot-reasoning`

Metric: accuracy (numeric exact match), standard vs chain-of-thought

| condition | score | 95% CI low | 95% CI high | n |
|---|---|---|---|---|
| standard | 0.375 | 0.125 | 0.750 | 8 |
| cot | 0.750 | 0.375 | 1.000 | 8 |

Minimum detectable effect at n=8, 80% power, alpha=0.05: **0.700**

Paired exact McNemar: b=3, c=0, p=0.250

Paper: Wei, Wang, Schuurmans, Bosma, Ichter, Xia, Chi, Le, Zhou (2022). Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. NeurIPS 2022 https://arxiv.org/abs/2201.11903

Limits: Exemplars reduced from 8 to 1; the fixture is 8 GSM8K-style items, not the full test split.

### `lost-in-the-middle`

Metric: accuracy by gold-document position; U-shape gap = edges - middle

| gold position | accuracy | n |
|---|---|---|
| 0 | 1.000 | 3 |
| 1 | 1.000 | 3 |
| 2 | 1.000 | 3 |
| 3 | 0.333 | 3 |
| 4 | 0.333 | 3 |
| 5 | 0.333 | 3 |
| 6 | 0.333 | 3 |
| 7 | 1.000 | 3 |
| 8 | 1.000 | 3 |
| 9 | 1.000 | 3 |

| context third | accuracy |
|---|---|
| first | 1.000 |
| middle | 0.333 |
| last | 1.000 |

U-shape gap (edges − middle): **0.667**

Minimum detectable effect at n=30, 80% power, alpha=0.05: **0.362**

Paper: Liu, Lin, Hewitt, Paranjape, Bevilacqua, Petroni, Liang (2024). Lost in the Middle: How Language Models Use Long Contexts. TACL 2024 https://arxiv.org/abs/2307.03172

Limits: 10 documents, 3 synthetic fact questions; the gap measures positional sensitivity of this fixture.

### `pass-at-k`

Metric: pass@k (unbiased estimator, mean over problems)

| problem | n samples | c correct |
|---|---|---|
| `pk-1` | 10 | 10 |
| `pk-2` | 10 | 5 |
| `pk-3` | 10 | 2 |
| `pk-4` | 10 | 0 |

Minimum detectable effect at n=4, 80% power, alpha=0.05: **0.991**

Paper: Chen, Tworek, Jun, Yuan, Pinto, Kaplan, Edwards, Burda, Joseph, Brockman, et al. (2021). Evaluating Large Language Models Trained on Code. https://arxiv.org/abs/2107.03374

Limits: Numeric answers, not HumanEval code execution; see module docstring.

### `react-tool-use`

Metric: accuracy with valid trajectory; trajectory validity reported separately

| component | rate |
|---|---|
| trajectory valid | 0.833 |
| answer correct | 0.667 |
| joined (valid and correct) | 0.667 |

Minimum detectable effect at n=6, 80% power, alpha=0.05: **0.809**

Paper: Yao, Zhao, Yu, Du, Shafran, Narasimhan, Cao (2023). ReAct: Synergizing Reasoning and Acting in Language Models. ICLR 2023 https://arxiv.org/abs/2210.03629

Limits: Single-hop lookup over 6 documents; answer-without-tool counts as invalid.

### `self-consistency`

Metric: accuracy after majority vote over k=5 sampled reasoning paths

| condition | score | 95% CI low | 95% CI high | n |
|---|---|---|---|---|
| greedy_cot | 0.500 | 0.167 | 0.833 | 6 |
| self_consistency | 0.833 | 0.500 | 1.000 | 6 |

| calibration | value |
|---|---|
| ECE | 0.0667 |
| MCE | 0.2000 |
| Brier | 0.0933 |
| verdict | mildly miscalibrated (0.05 <= ECE < 0.10) |

| confidence bin | n | mean confidence | accuracy | gap |
|---|---|---|---|---|
| 0.6–0.7 | 2 | 0.600 | 0.500 | -0.100 |
| 0.8–0.9 | 1 | 0.800 | 1.000 | 0.200 |
| 0.9–1.0 | 3 | 1.000 | 1.000 | 0.000 |

Minimum detectable effect at n=6, 80% power, alpha=0.05: **0.809**

Paired exact McNemar: b=2, c=0, p=0.500

Paper: Wang, Wei, Schuurmans, Le, Chi, Narang, Chowdhery, Zhou (2023). Self-Consistency Improves Chain of Thought Reasoning in Language Models. ICLR 2023 https://arxiv.org/abs/2203.11171

Limits: Fixture of 6 items with 5 recorded paths each; not the paper's 8 benchmarks.

### `self-refine`

Metric: accuracy per refinement round (round 0 = no refinement)

| refine round | accuracy | 95% CI low | 95% CI high |
|---|---|---|---|
| 0 | 0.333 | 0.000 | 0.667 |
| 1 | 0.500 | 0.167 | 0.833 |
| 2 | 0.667 | 0.333 | 1.000 |
| 3 | 0.833 | 0.500 | 1.000 |

Minimum detectable effect at n=6, 80% power, alpha=0.05: **0.809**

Paper: Madaan, Tandon, Gupta, Hallinan, Gao, Wiegreffe, Alon, Dziri, Prabhumoye, Yang, et al. (2023). Self-Refine: Iterative Refinement with Self-Feedback. NeurIPS 2023 https://arxiv.org/abs/2303.17651

Limits: Feedback folded into the refine prompt; exact-match grader, no model judge.

## Manifest

| field | value |
|---|---|
| equalizer_version | `0.1.0` |
| python | `3.9.6` |
| platform | `macOS-27.3-arm64-arm-64bit` |
| seed | `0` |
| workers | `8` |
| started_at | `2026-12-23T03:23:35.748645+00:00` |
| duration_seconds | `0.427174` |
| command | `equalizer run --model fixture` |

## Execution

| field | value |
|---|---|
| calls | `91` |
| retries | `0` |
| failures | `0` |
| cache_hits | `0` |
| total_latency_ms | `0.142` |
| mean_latency_ms | `0.002` |

## Reproduce

```sh
equalizer run --model fixture
```
