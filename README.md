# Equalizer

**Parasource's SWE harness, built natively on the Perplexity CLI.**

The CLI is the base: `perplexity computer exec` runs the agent, and the CLI
itself loads Equalizer's skills into every session in a folder. Equalizer adds
the two things no CLI has — **proof that the work is correct**, and **a bounded
loop that acts on that proof** — as a native extension pack plus one static
driver binary.

```
$ equalizer init                      # once per repository: install the pack
$ equalizer run -p "make the failing test pass" --test "cargo test" --attempts 3

  attempt 1/3  FAIL  41.2s  84 events
      | error[E0308]: mismatched types
  attempt 2/3  PASS  22.7s  31 events

  session   https://www.perplexity.ai/computer/tasks/…
  state     Finished
  verified  yes — `cargo test` passed
```

## The three layers

| Layer | What it is | Where it lives |
|---|---|---|
| **The extension pack** | Two repository skills + standing rules that the Perplexity CLI loads natively into every session | `.agents/skills/`, `AGENTS.md` |
| **The driver** | One static Rust binary: run → verify → resume, bounded by `--attempts` | `equalizer` |
| **The base** | `perplexity computer exec` — the agent, tools, and models, closed source and improving upstream | the CLI on `PATH` |

The harness does not reimplement the agent, the tools, or the model client.
Duplicated work drifts; the CLI's own improvements land here for free.

### The pack

`equalizer init` writes into any repository:

- `.agents/skills/equalizer-swe/SKILL.md` — the task loop: understand,
  reproduce, minimal change, verify with a real command, report honestly.
- `.agents/skills/equalizer-verify/SKILL.md` — how to act on a failed check:
  read the whole output, find the first error, fix the cause, re-run.
- An `AGENTS.md` section, marker-bounded so `init` is idempotent and human
  rules survive.

These are the CLI's documented extension points, so they apply to **any**
session the CLI starts in that folder — interactive `perplexity computer`,
headless `exec`, `/goal`, `/ship` — not only to runs launched by Equalizer.

The pack is embedded in the binary from `pack/` at the repository root; the
Equalizer repository itself is initialized from the same files, so
`diff -r pack/skills .agents/skills` is the dogfood check and must be empty.
The `AGENTS.md` section is merged between the markers in this file, not copied
under `.agents/`.

### The driver

`equalizer run`:

1. Starts a session in the working copy with `--skill equalizer-swe` loaded on
   the first message (only when the pack is installed — the CLI rejects a skill
   that is not there, so the driver checks first).
2. Runs the task headless: `--json`, `--on-interaction deny`, `--no-project`.
3. Runs `--test CMD` and decides pass/fail itself. "Finished" is not "correct".
4. On red: resumes the **same session** with the failure — first error line
   first, then the log tail — bounded by `--attempts`.
5. Records every attempt in `.equalizer/run.jsonl`: prompt, session, output,
   cost.

Non-retryable stops never retry. The CLI's documented exit statuses are
interpreted, not forwarded:

| CLI exit | Equalizer says | Remedy |
|---|---|---|
| 6 | `NotEnabled` | Computer needs a paid plan |
| 9 | `OutOfCredits` | check billing |
| 5 | `NeedsInput` | open the session link |
| 3, 4 | `SignedOut` | `perplexity login --device-auth` |
| 8 | `UpdateRequired` | `perplexity update` |
| 124 | `TimedOut` | raise `--timeout` or split the task |
| 7 | `Unavailable` | retry later |

Error events are read for their `code` as well, so a stop is classified
correctly even if the status ever disagrees with the event.

## Install

```sh
cd rust/equalizer
cargo build --release
cp target/release/equalizer ~/.local/bin/equalizer

equalizer init        # in each repository you want to work this way
equalizer doctor      # pack, CLI, plan — in that order
```

## Use

```sh
# any task, checked against the test suite, up to three attempts
equalizer run -p "make the failing test pass" --test "cargo test" --attempts 3

# a specific model and effort, headless-safe
equalizer run -p "add the retry wrapper" --test "make check" \
  --model pplx_asi_deepseek_v4_1_flash_1214 --effort high

# machine-readable records
equalizer run -p "fix the flaky test" --test "pytest -q" --json --out run.json

# another checkout
equalizer run --dir ../other-repo -p "fix it" --test "go test ./..."

# continue a session that stopped for input
equalizer run --resume https://www.perplexity.ai/computer/tasks/… -p "carry on"
```

Model ids come from the CLI: `perplexity computer models --efforts`. The
harness never guesses them.

| Flag | Meaning |
|---|---|
| `-p, --prompt <TEXT>` | what to build or fix (required) |
| `--test <CMD>` | pass/fail command run after each attempt |
| `--attempts <N>` | runs in total when verification stays red (default 1) |
| `--skill <NAME>` | skill for the first message (default: `equalizer-swe` when installed) |
| `--model <ID>` / `--effort <LEVEL>` | handed to the CLI |
| `--timeout <DUR>` | per-run limit, e.g. `20m` |
| `--resume <SESSION>` | continue an existing session |
| `--dir <PATH>` | working copy (default: here; refuses `$HOME`) |
| `--max-verify-output <N>` | characters of check log kept (default 4000) |
| `--interactive` | stop and report when the session asks a question |
| `--json` / `--out` / `--events` | report to stdout / file / merged NDJSON |

### Exit codes

| Code | Meaning |
|---|---|
| 0 | finished, and verified if `--test` was given |
| 1 | finished, but verification never passed |
| 2 | bad usage, or the CLI could not run |
| 3 | the CLI stopped for its own reason — see the remedy |

## Tests

```sh
cargo test --release
```

34 tests. Unit tests cover argument construction, exit-code and error-event
mapping, feedback text, pack install/merge, and the pack's frontmatter
contract. Integration tests drive the real binary against a stub `perplexity`
on `PATH` that speaks the documented surface — NDJSON events,
`--output-last-message`, documented exit codes — proving the loop, resume
behaviour, `--skill` first-message-only loading, the budget, and every failure
class without a paid plan or a network call. The stub doubles as a contract
test: if the CLI's headless interface changes shape, these fail first.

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
    │   ├── pack.rs              embeds the pack; init; first-error extraction
    │   ├── perplexity.rs        driver: argv, NDJSON, exit-code mapping
    │   ├── pipeline.rs          run → verify → resume loop
    │   ├── session.rs           append-only run records
    │   └── main.rs              CLI, init, doctor
    └── tests/integration.rs
```

`src/equalizer/` and `tests/` at the repository root are an earlier Python
project that shares the name; unrelated to the harness, not built by `cargo`.

## Status

Everything checkable without a Computer-enabled account is checked: the pack
installs and is dogfooded here, the driver builds and passes 34 tests, and
`equalizer doctor` reports the pack, the CLI, and the plan gate against the
real signed-in account. A live end-to-end run needs a paid plan — this account
is on the free plan, where the CLI exits 6 — and one thing is not checkable
until then: that the CLI accepts `--skill equalizer-swe` for a repository skill
in a headless `exec` (the flag and the skill are both documented; the pairing
has not been observed live).

## License

MIT
