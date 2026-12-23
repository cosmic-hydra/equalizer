# Equaliser

**A software-engineering agent.** You run it inside a repository, describe what
you want, and it reads the code, edits it, runs the tests, and loops until the
work is done or it runs out of steps.

Single static binary. No runtime to install.

```
$ equaliser -p "the area test is failing, fix it"

done: area() multiplies now; test passes

[mock · 4 step(s), 0 blocked, session .equaliser/session-1797997046.jsonl]
```

## Build and install

```sh
cd rust/equaliser
cargo build --release
cp target/release/equaliser ~/.local/bin/        # anywhere on PATH
equaliser --version
```

Rust 1.75+. The binary is ~1.9 MB and starts in single-digit milliseconds,
because a coding agent is invoked dozens of times an hour and startup is the
part you feel.

## Use

```sh
equaliser                             # interactive session in this repo
equaliser -p "fix the failing test"   # one task, then exit
echo "add a --json flag" | equaliser  # task from stdin
```

Point it at a model:

```sh
export EQUALISER_API_KEY=...        # or --api-key-file ~/.equaliser.key
equaliser -m deepseek/deepseek-v4.1-flash-1214 \
          --endpoint https://openrouter.ai/api/v1/chat/completions \
          -p "make the tests pass" --allow-bash
```

Modes decide what it may touch:

| mode | edits | shell |
|---|---|---|
| `plan` | no | no |
| `auto` (default) | yes | only with `--allow-bash` |
| `yolo` | yes | yes |

## The action space

The agent does not write shell for everything. It emits one tool call per turn,
as a fenced JSON block:

```json
{"thought": "read the implementation", "tool": "view", "args": {"path": "geo.py"}}
```

| tool | does | refuses |
|---|---|---|
| `view` | numbered lines, windowed | paths outside the workspace |
| `list` | directory listing | same |
| `create` | new file | overwriting an existing file |
| `str_replace` | exact, unique replacement | 0 matches, or more than 1 |
| `insert` | insert lines at a line number | — |
| `bash` | shell with a timeout | deny-list, credential paths |
| `search` | grep the tree | — |
| `finish` | stop and report | — |

That narrowness is the design. `str_replace` requiring a unique match is the
difference between an agent that patches the right line and one that silently
patches the wrong one and then reports success.

## Guardrails, and what they are not

- Paths are lexically normalised and must resolve inside the workspace.
- `rm -rf` is judged by its **target**, not a prefix: `rm -rf /tmp/build` is
  fine, `rm -rf /`, `/etc`, `/usr`, `~` are refused.
- Key material and credential directories are refused in any mode.
- Shell commands run under a wall-clock timeout and the output is capped.

**This is a seatbelt, not a sandbox.** A determined command can still do damage,
and the deny-list is a list of known-bad patterns, not a proof. If you need a
real boundary, run the agent inside a container or a VM.

## Context and memory

- `EQUALISER.md` or `AGENTS.md` is discovered by walking up from the working
  directory and prepended to the system prompt.
- Failed attempts become explicit lessons in the system prompt (the Reflexion
  idea), so the agent stops retrying the same refusal instead of looping.
- The transcript drops oldest observation pairs past a character budget rather
  than truncating the task itself.
- Every turn is appended to `.equaliser/session-*.jsonl` as it happens, so a
  crash still leaves a readable record.

## Environment lesson worth keeping

On macOS system Python, compiled bytecode is cached **centrally** at
`~/Library/Caches/com.apple.python`, not in `./__pycache__`. An edit that keeps
the same byte length inside the same second can therefore still execute the old
code — the test keeps failing after a correct fix. The agent is told this, and
the workaround is:

```sh
PYTHONPYCACHEPREFIX=$(mktemp -d) python3 -m pytest -q
```

## Testing

```sh
cd rust/equaliser && cargo test --release     # 14 tests
```

The tools are tested directly: path escape, deny-list, credential markers,
unique-match editing, clobber refusal, plan-mode refusal, shell gating, exit
codes. The agent loop is tested end to end by replaying a scripted trajectory
through a real repository — `--mock <script.json>` — which is how a failing test
becomes a passing one without a credential.

## Layout

```
rust/equaliser/       the agent (this is the product)
  src/agent.rs        the loop: one model call, one tool call, one observation
  src/tools.rs        the action space and the guards
  src/model.rs        OpenAI-compatible client + scripted mock
  src/prompt.rs       system prompt, project context, lessons
  src/session.rs      append-only transcript
  src/main.rs         CLI, modes, REPL
```

Earlier in this repository's history there is a Python **evaluation** harness
(`src/equaliser/`, `tests/`). It measures models; it is not this agent and is
not used by it. It remains for reference.

## Not implemented yet

- MCP servers and subagents
- Multi-file patch planning beyond one edit per turn
- A sandbox (see above)
- Token accounting and cost reporting

Apache-2.0.
