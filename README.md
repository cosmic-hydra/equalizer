# Equalizer

**Parasource's SWE harness.** You give it a task and a command that decides
pass/fail. It runs the task, checks the command, and if the check is red it goes
back into the same session with the failure text — until the check is green or
the attempt budget runs out.

```
$ equalizer run -p "the area test is failing, fix it" --test "cargo test" --attempts 3

  attempt 1/3  FAIL  41.2s  84 events
      | error[E0308]: mismatched types
  attempt 2/3  PASS  22.7s  31 events

  session   https://www.perplexity.ai/computer/tasks/…
  state     Finished
  verified  yes — `cargo test` passed
```

Single static binary. No runtime to install.

## Why it exists

The agent loop is not the interesting part any more — it is a solved,
well-provisioned service that keeps getting better without you. What is still
missing from every CLI is the thing software actually needs: **proof that the
work is correct, and a bounded loop that acts on the proof.**

`perplexity computer exec` runs a task and stops. It does not know whether the
result compiles, passes tests, or landed in the right repo. Equalizer is the
layer that does, and it is deliberately small:

| Equalizer adds | Because |
| --- | --- |
| `--test CMD` verification | "finished" is not "correct" |
| bounded resume loop | a failure is information, not an ending |
| exit-code → remedy table | a bare `6` is not an instruction |
| `.equalizer/run.jsonl` records | a two-hour job must be auditable |
| refuses to run in `$HOME` | a SWE run in your home folder is a mistake |
| `--on-interaction deny` | scripts cannot answer a question |

The harness does not reimplement the agent, the tools, or the model client. It
drives the Perplexity CLI, whose headless interface is the base it is built on,
so upstream improvements land for free.

## Install

```sh
cd rust/equalizer
cargo build --release
cp target/release/equalizer ~/.local/bin/equalizer
```

Requires the Perplexity CLI on `PATH` and an account with Computer access:

```sh
equalizer doctor
```

`doctor` is the first thing to run when something is wrong: it reports the CLI
version, the signed-in account, and whether Computer is actually enabled.

## Use

```sh
# one task, checked against the test suite, up to three attempts
equalizer run -p "make the failing test pass" --test "cargo test" --attempts 3

# a build has to be green, and the record must be machine-readable
equalizer run -p "add the retry wrapper" --test "make check" --json --out run.json

# point at another checkout
equalizer run --dir ../other-repo -p "fix the flaky test" --test "pytest -q"

# continue a session that stopped for input
equalizer run --resume https://www.perplexity.ai/computer/tasks/… -p "carry on"
```

### Options

| Flag | Meaning |
| --- | --- |
| `-p, --prompt <TEXT>` | what to build or fix (required) |
| `--test <CMD>` | pass/fail command run after each attempt |
| `--attempts <N>` | runs in total when verification stays red (default 1) |
| `--model <ID>` | model id handed to the CLI |
| `--effort <LEVEL>` | reasoning effort handed to the CLI |
| `--timeout <DUR>` | per-run limit, e.g. `20m` |
| `--resume <SESSION>` | continue an existing session url or id |
| `--dir <PATH>` | working copy to run in (default: here) |
| `--max-verify-output <N>` | characters of verification log kept (default 4000) |
| `--interactive` | stop and report instead of auto-declining a question |
| `--json` / `--out <PATH>` | report to stdout / to a file |
| `--events <PATH>` | merged NDJSON event stream |

### Exit codes

| Code | Meaning |
| --- | --- |
| 0 | finished, and verified if `--test` was given |
| 1 | finished, but verification never passed |
| 2 | bad usage, or the CLI could not run |
| 3 | the CLI stopped for its own reason — see `remedy` |

The CLI's own statuses are interpreted rather than forwarded: `6` (Computer not
on the plan), `9` (credits), `5` (needs input), `3`/`4` (signed out), `8` (update
required), `124` (timeout) each become a named outcome with the command that
fixes it. Non-retryable stops are never retried — retrying a plan problem only
wastes time.

## Records

Each run appends to `.equalizer/run.jsonl` in the working copy, and per-attempt
`answer.txt` and `events.ndjson` land in `.equalizer/runs/<stamp>-<n>/`. After a
long job you can answer: which prompt, which session, what the verification said,
what it cost.

## Tests

```sh
cargo test --release
```

22 tests. The unit tests cover argument construction, exit-code mapping, feedback
text and log truncation. The integration tests put a **stub** named `perplexity`
first on `PATH` that speaks the documented surface — NDJSON events,
`--output-last-message`, documented exit codes — and drive the real binary
against it, so the loop, the resume behaviour, the budget, and every failure
class are proven without a paid plan or a network call.

That stub is also a contract test: if the CLI's headless interface changes shape,
these fail here before anything else does.

## Layout

```
rust/equalizer/
├── src/
│   ├── main.rs        CLI, doctor, human and JSON output
│   ├── perplexity.rs  driver: argv, NDJSON parsing, exit-code mapping
│   ├── pipeline.rs    the run → verify → resume loop
│   └── session.rs     append-only run records
└── tests/
    └── integration.rs end-to-end against a stub CLI
```

`src/equalizer/` and `tests/` at the repository root are an earlier Python
project that shares the name; they are unrelated to the harness and not built by
`cargo`.

## Status

The driver, the loop, the records and the failure taxonomy are complete and
tested. A live end-to-end run needs an account with Computer access: this one is
on the free plan, where the CLI exits 6. `equalizer doctor` reports that plainly
instead of failing obscurely.

## License

MIT
