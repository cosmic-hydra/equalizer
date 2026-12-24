# Equalizer

**Parasource's SWE harness, built natively on the Perplexity Agent API.**

The Agent API is the engine: pay-as-you-go, no subscription, from
`api.perplexity.ai`. Equalizer owns the loop around it — a declared tool set
executed locally in the working copy, a verification command, a bounded resume
that feeds failures back into the same conversation, and structured run
records with exact token and dollar costs.

```
$ export PERPLEXITY_API_KEY=pplx-…        # once, from perplexity.ai/account/api
$ equalizer run -p "make the failing test pass" --test "cargo test" --attempts 3

  attempt 1/3  FAIL  41.2s  6 steps, 12 tool calls
      | error[E0308]: mismatched types
  attempt 2/3  PASS  22.7s  4 steps, 7 tool calls

  run         1798099390
  state       Finished
  verified    yes — `cargo test` passed
  cost        $0.0183  (94k in / 2.1k out tokens)
```

## Why the Agent API

The Perplexity Computer CLI needs a paid Max plan, and its binary is closed
source — the `perplexityai/perplexity` repository ships documentation only, so
there is no CLI source to build on. The Agent API is what Perplexity
publishes for builders instead, and its documentation is the contract this
driver codes against:

- `POST /v1/agent` with `model`, `instructions`, `input`, `tools`,
  `max_steps` — one engine for OpenAI, Anthropic, Google, and Perplexity
  models, billed per token with the exact cost in every response.
- Custom functions the caller executes: the model asks, the harness runs the
  call locally, the result goes back into the conversation.
- No subscription: an API key with credit is the whole prerequisite.

Equalizer does not reimplement a model client or a protocol; it implements
the loop the API documents — declare tools, run each `function_call`, replay
the conversation verbatim (call ids and `thought_signature` fields included)
until the model answers.

## The three layers

| Layer | What it is | Where it lives |
|---|---|---|
| **The extension pack** | Two repository skills + standing rules, loaded into every run's system prompt | `.agents/skills/`, `AGENTS.md` |
| **The driver** | One Rust binary: the agent loop with local tools, verify → resume, records | `equalizer` |
| **The engine** | `POST /v1/agent` — models, tool protocol, billing | `api.perplexity.ai` |

### The pack

`equalizer init` writes into any repository:

- `.agents/skills/equalizer-swe/SKILL.md` — the task loop: understand,
  reproduce, minimal change, verify with a real command, report honestly.
- `.agents/skills/equalizer-verify/SKILL.md` — how to act on a failed check:
  read the whole output, find the first error, fix the cause, re-run.
- An `AGENTS.md` section, marker-bounded so `init` is idempotent and human
  rules survive.

`run` composes the system prompt (`instructions`) from these: the harness
discipline, the repository's `AGENTS.md` rules, and the loaded skills — so
the model that answers carries the Equalizer discipline regardless of which
provider's engine it runs on. The pack is embedded in the binary from `pack/`
at the repository root; the Equalizer repository itself is initialized from
the same files, so `diff -r pack/skills .agents/skills` is the dogfood check
and must be empty (the `AGENTS.md` section is merged between the markers in
this file, not copied under `.agents/`).

### The driver

`equalizer run`:

1. Composes the system prompt: harness discipline + `AGENTS.md` + the pack's
   skill (or `--skill`, repeatable).
2. Declares four local tools — `bash`, `read_file`, `write_file`, `edit_file` —
   anchored to the working copy, outputs bounded.
3. Runs the loop: each response's `function_call` items are executed locally
   and their results returned as `function_call_output` in the replayed
   conversation, until the model answers — bounded on both sides by
   `--max-steps` and a wall clock.
4. Runs `--test CMD` and decides pass/fail itself. "Finished" is not
   "correct".
5. On red: continues the **same conversation** with the failure — first error
   line first, then the log tail — bounded by `--attempts`.
6. Records every attempt in `.equalizer/run.jsonl`: prompt, steps, tool
   calls, tokens, dollars, verification. The conversation itself is saved to
   `.equalizer/runs/<stamp>/conversation.json`, so any run can be resumed.

Non-retryable stops never retry. The API's HTTP statuses are interpreted, not
forwarded:

| The API says | Equalizer says | Remedy |
|---|---|---|
| no key, 401 | `SignedOut` | export `PERPLEXITY_API_KEY` |
| 402 | `OutOfCredits` | top up at perplexity.ai/account/api |
| 429 | `RateLimited` | retry later, or lower the model or effort |
| 5xx / no route | `Unavailable` | retry later |
| wall clock | `TimedOut` | raise `--timeout`, or split the task |
| local bound | `StepBudget` | raise `--max-steps`, or split the task |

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

# a specific engine
equalizer run -p "add the retry wrapper" --test "make check" \
  --model anthropic/claude-sonnet-5-6

# or a tuned bundle: model, prompt shape, and step budget in one field
equalizer run -p "fix the flaky test" --test "pytest -q" --effort xhigh

# machine-readable records
equalizer run -p "fix it" --test "pytest -q" --json --out run.json

# another checkout
equalizer run --dir ../other-repo -p "fix it" --test "go test ./..."

# continue a previous run's conversation with a new instruction
equalizer run --resume 1798099390 -p "also handle the empty-string case"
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
| `--model <ID>` | Agent API model, `provider/model` (default `openai/gpt-6.2-sol`) |
| `--effort <LEVEL>` | a tuned model bundle instead of a bare model |
| `--max-steps <N>` | bound on tool-calling rounds per attempt (default 40) |
| `--timeout <DUR>` | per-attempt wall clock, e.g. `20m` |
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

56 tests. Unit tests cover status mapping, tool behaviour (execution, bounds,
anchoring, ambiguity), prompt composition (frontmatter, rules, defaults),
duration parsing, feedback text, and pack install/merge. Integration tests
drive the real binary against a stub `/v1/agent` server written in Python
stdlib that speaks the documented surface — request shape, `function_call`
round trips, `usage` accounting — proving the loop, local tool execution,
resume behaviour (within a run and across runs), the step budget, and every
failure class without a key or a network call. The stub doubles as a contract
test: if the Agent API's request or response shape changes, these fail first.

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
    │   ├── agent.rs             the /v1/agent driver: loop, replay, Stopped
    │   ├── tools.rs             bash / read_file / write_file / edit_file
    │   ├── prompt.rs            instructions: discipline + rules + skills
    │   ├── pipeline.rs          run → verify → resume loop
    │   ├── session.rs           append-only run records
    │   ├── pack.rs              embeds the pack; init; first-error extraction
    │   └── main.rs              CLI, init, doctor
    └── tests/
        ├── stub_agent_api.py    the stub Agent API server
        └── integration.rs        end-to-end tests against the stub
```

`src/equalizer/` and `tests/` at the repository root are an earlier Python
project that shares the name; unrelated to the harness, not built by `cargo`.

## Status

Everything checkable without an API key is checked: the pack installs and is
dogfooded here, the driver builds and passes 56 tests against a contract
stub, and `equalizer doctor` reports the pack, the key, and the endpoint. A
live end-to-end run needs a key with credit at perplexity.ai/account/api —
pay-as-you-go, no subscription — which is the whole prerequisite this
architecture has. The Perplexity Computer CLI (and its paid plan) is no longer
a dependency of any kind.

## License

MIT
