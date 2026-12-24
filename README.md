# Equalizer

**Parasource's SWE harness, built natively on the Perplexity Agent API.**

A state-of-the-art coding harness in one static Rust binary: a persistent
shell, structured search, exact-match edits, a verification command that
decides pass/fail, a bounded resume loop that feeds failures back into the
same conversation, a cost budget the loop enforces on itself, an interactive
`chat` with slash commands — and pay-as-you-go pricing with no subscription
of any kind.

```
$ export PERPLEXITY_API_KEY=pplx-…        # once, from perplexity.ai/account/api
$ equalizer run -p "make the failing test pass" --test "cargo test" --attempts 3

  attempt 1/3  FAIL  41.2s  6 steps, 12 tool calls  $0.0112
      | error[E0308]: mismatched types
  attempt 2/3  PASS  22.7s  4 steps, 7 tool calls  $0.0071

  run         1798099390
  state       Finished
  verified    yes — `cargo test` passed
  cost        $0.0183  (94k in / 2.1k out tokens)
  changes
      src/parser.rs | 2 +-
      1 file changed, 1 insertion(+), 1 deletion(-)
```

## What a SoTA harness has, and what Equalizer does

| Capability | Codex / Claude Code | Equalizer |
|---|---|---|
| Agent loop with local tools | ✓ | ✓ — the documented Agent API loop, owned by the harness |
| Persistent shell (`cd`, `export` survive) | ✓ | ✓ — one `sh` per run, sentinel protocol, crash-trap so `exit` is reported not fatal |
| Structured search | Grep / Glob tools | ✓ — `grep` (ripgrep, `grep -rn` fallback), `glob` (pure matcher, `**` support) |
| Exact-match edit with ambiguity refusal | ✓ | ✓ — `edit_file`, plus anchored `read_file` / `write_file` |
| Verification discipline | prompts | ✓ — `--test CMD` decides pass/fail; "Finished" is never "correct" |
| Resume on failure, same conversation | session resume | ✓ — bounded by `--attempts`, first error line first |
| Interactive mode | full TUI | `chat`: REPL with `/cost /diff /model /effort /compact /status /exit`, conversation saved per turn |
| Model fallback | provider pick | ✓ — `--model a --model b …` up to 5, tried in order by the API |
| Retry with backoff | ✓ | ✓ — 429/5xx retried (`--retries`), never 4xx |
| Cost budget | usage limits | ✓ — `--max-cost USD` checked before every request, run-wide |
| Context compaction | compact command | ✓ — old tool outputs compacted above `--compact-chars`, recent steps verbatim |
| Prompt caching | automatic | ✓ — stable `prompt_cache_key` per run, the API's documented prefix reuse |
| Safety rails | permission modes | a denylist (`sudo`, `rm -rf` root-ish, pipe-to-shell, force push) declined with a reason the model can read; `--yolo` overrides |
| Repo rules + skills | AGENTS.md / skills | ✓ — `equalizer init` installs the pack; rules and skills compose the system prompt |
| Records | session logs | ✓ — `.equalizer/run.jsonl` with steps, tool calls, tokens, dollars, and the diff; `conversation.json` per run, resumable |
| Pricing | subscription | pay-as-you-go API credit; no subscription exists to need |

Not in Equalizer, on purpose: a TUI (the terminal is the UI), hosted
multi-agent research delegation (the API's `multi_agent` is a research
feature, not a local-tool feature), image input, and MCP connectors. Each is
a documented Agent API capability that can be added without touching the
loop.

## The three layers

| Layer | What it is | Where it lives |
|---|---|---|
| **The extension pack** | Two repository skills + standing rules, loaded into every run's system prompt | `.agents/skills/`, `AGENTS.md` |
| **The driver** | One Rust binary: the agent loop with local tools, verify → resume, budgets, records | `equalizer` |
| **The engine** | `POST /v1/agent` — models, fallback chain, tool protocol, billing | `api.perplexity.ai` |

### The pack

`equalizer init` writes into any repository:

- `.agents/skills/equalizer-swe/SKILL.md` — the task loop: understand,
  reproduce, minimal change, verify with a real command, report honestly.
- `.agents/skills/equalizer-verify/SKILL.md` — how to act on a failed check:
  read the whole output, find the first error, fix the cause, re-run.
- An `AGENTS.md` section, marker-bounded so `init` is idempotent and human
  rules survive.

`run` and `chat` compose the system prompt (`instructions`) from these: the
harness discipline, the repository's `AGENTS.md` rules, and the loaded skills
— so the engine that answers carries the Equalizer discipline regardless of
which provider's model it is. The pack is embedded in the binary from
`pack/` at the repository root; the Equalizer repository itself is
initialized from the same files, so `diff -r pack/skills .agents/skills` is
the dogfood check and must be empty (the `AGENTS.md` section is merged
between the markers in this file, not copied under `.agents/`).

### The driver

`equalizer run`:

1. Composes the system prompt: harness discipline + `AGENTS.md` + the pack's
   skill (or `--skill`, repeatable).
2. Declares six local tools, anchored to the working copy, outputs bounded:
   `bash` (persistent shell), `grep`, `glob`, `read_file`, `write_file`,
   `edit_file`.
3. Runs the loop: each response's `function_call` items are executed locally
   and their results returned as `function_call_output` in the replayed
   conversation — bounded on both sides by `--max-steps`, a wall clock, a
   dollar budget, and compaction when the replay grows.
4. Sends a stable `prompt_cache_key` so the provider reuses the run's
   prefix; retries 429/5xx with backoff, never 4xx.
5. Runs `--test CMD` and decides pass/fail itself.
6. On red: continues the **same conversation** with the failure — first
   error line first — bounded by `--attempts`.
7. Records every attempt in `.equalizer/run.jsonl`: prompt, steps, tool
   calls, tokens, dollars, verification, and the git diff. The conversation
   is saved to `.equalizer/runs/<stamp>/conversation.json`; any run can be
   resumed.

Non-retryable stops never retry. The API's HTTP statuses are interpreted,
not forwarded:

| The API says | Equalizer says | Remedy |
|---|---|---|
| no key, 401 | `SignedOut` | export `PERPLEXITY_API_KEY` |
| 402 | `OutOfCredits` | top up at perplexity.ai/account/api |
| 429 (after retries) | `RateLimited` | retry later, or lower the model or effort |
| 5xx / no route (after retries) | `Unavailable` | retry later |
| wall clock | `TimedOut` | raise `--timeout`, or split the task |
| step bound | `StepBudget` | raise `--max-steps`, or split the task |
| cost bound | `CostBudget` | raise `--max-cost`, or split the task |

## Install

```sh
cd rust/equalizer
cargo build --release
cp target/release/equalizer ~/.local/bin/equalizer

export PERPLEXITY_API_KEY=pplx-…   # from perplexity.ai/account/api
equalizer init                     # in each repository you want to work this way
equalizer doctor                   # pack, key, endpoint — in that order
```

## Use

```sh
# any task, checked against the test suite, up to three attempts
equalizer run -p "make the failing test pass" --test "cargo test" --attempts 3

# a fallback chain: if the first engine fails, the API tries the next
equalizer run -p "add the retry wrapper" --test "make check" \
  --model openai/gpt-6.2-sol --model anthropic/claude-sonnet-5-6

# or a tuned bundle: model, prompt shape, and step budget in one field
equalizer run -p "fix the flaky test" --test "pytest -q" --effort xhigh

# bounded spend, bounded steps
equalizer run -p "migrate the schema" --test "pytest -q" --max-cost 2.00 --max-steps 60

# machine-readable records
equalizer run -p "fix it" --test "pytest -q" --json --out run.json

# another checkout
equalizer run --dir ../other-repo -p "fix it" --test "go test ./..."

# continue a previous run's conversation with a new instruction
equalizer run --resume 1798099390 -p "also handle the empty-string case"

# interactive: same tools, same rules, human at the keyboard
equalizer chat
eq> /model anthropic/claude-opus-5-6
eq> why does the parser reject "1e10"?
…
eq> /cost
eq> /exit
```

Model ids come from the Agent API catalog
(docs.perplexity.ai → Agent API → Models), in `provider/model` form. The
harness never guesses them; the default is `openai/gpt-6.2-sol`.

| Flag | Meaning |
|---|---|
| `-p, --prompt <TEXT>` | what to build or fix (required) |
| `--test <CMD>` | pass/fail command run after each attempt |
| `--attempts <N>` | runs in total when verification stays red (default 1) |
| `--skill <NAME>` | skill loaded into the system prompt; repeatable (default: `equalizer-swe` when the pack is installed) |
| `--model <ID>` | engine, `provider/model`; repeat for a fallback chain, up to 5 (default `openai/gpt-6.2-sol`) |
| `--effort <LEVEL>` | a tuned model bundle instead of a bare model |
| `--max-steps <N>` | bound on tool-calling rounds per attempt (default 40) |
| `--timeout <DUR>` | per-attempt wall clock, e.g. `20m` |
| `--max-cost <USD>` | dollar bound for the whole run (default none) |
| `--compact-chars <N>` | replay budget before old tool outputs are compacted (default 60000) |
| `--retries <N>` | retries on 429/5xx with backoff (default 2) |
| `--yolo` | let the denylisted shell commands through |
| `--resume <RUN>` | continue a previous run: its stamp, or a path to its `conversation.json` |
| `--dir <PATH>` | working copy (default: here; refuses `$HOME`) |
| `--max-verify-output <N>` | characters of check log kept (default 4000) |
| `--json` / `--out` / `--events` | report to stdout / file / merged NDJSON |

### Exit codes

| Code | Meaning |
|---|---|
| 0 | finished, and verified if `--test` was given |
| 1 | finished, but verification never passed |
| 2 | bad usage |
| 3 | the API stopped for its own reason — see the named remedy |

## Tests

```sh
cargo test --release
```

77 tests. Unit tests cover status mapping and retryability, request-body
construction (chain vs model, effort, cache key, caps), compaction, the
glob matcher, the denylist, the persistent-shell protocol (statefulness,
exit-trap, stdin safety), tool behaviour, prompt composition, duration
parsing, feedback text, and pack install/merge. Integration tests drive the
real binary against a stub `/v1/agent` server written in Python stdlib that
speaks the documented surface — proving the loop, local tool execution,
shell state across calls, resume within and across runs, retry with
backoff, the cost budget, the fallback chain, diff capture, `chat`, and
every failure class without a key or a network call. The stub doubles as a
contract test: if the Agent API's shape changes, these fail first.

## Layout

```
├── pack/                        the extension pack (single source of truth)
│   ├── AGENTS.md
│   └── skills/
│       ├── equalizer-swe/SKILL.md
│       └── equalizer-verify/SKILL.md
├── .agents/skills/              the dogfood: this repo, initialized from pack/
├── AGENTS.md
└── rust/equalizer/
    ├── src/
    │   ├── agent.rs             the /v1/agent driver: loop, replay, retries, budgets
    │   ├── tools.rs             bash (persistent shell), grep, glob, files; denylist
    │   ├── prompt.rs            instructions: discipline + rules + skills
    │   ├── pipeline.rs          run → verify → resume loop; diff capture
    │   ├── session.rs           append-only run records
    │   ├── pack.rs              embeds the pack; init; first-error extraction
    │   └── main.rs              CLI: init, run, chat, doctor
    └── tests/
        ├── stub_agent_api.py    the stub Agent API server
        └── integration.rs        end-to-end tests against the stub
```

`src/equalizer/` and `tests/` at the repository root are an earlier Python
project that shares the name; unrelated to the harness, not built by
`cargo`.

## Status

Everything checkable without an API key is checked: the pack installs and is
dogfooded here, the driver builds and passes 77 tests against a contract
stub, and `equalizer doctor` reports the pack, the key, and the endpoint. A
live end-to-end run needs a key with credit at perplexity.ai/account/api —
pay-as-you-go, no subscription — which is the whole prerequisite this
architecture has. The Perplexity Computer CLI (and its paid plan) is not a
dependency of any kind, and the closed-source CLI's own docs are the only
upstream contract the driver codes against.

## License

MIT
