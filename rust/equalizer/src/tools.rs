//! The local tools the agent may call.
//!
//! The Agent API never executes a custom function — the caller does. These
//! are Equalizer's, modelled on what a state-of-the-art coding agent needs:
//!
//! - `bash` — one **persistent shell** for the whole run: `cd`, exported
//!   variables, and activated environments survive between calls, like a
//!   developer's own terminal. Each command's stdin is `/dev/null`, so a
//!   program that asks a question fails instead of eating the protocol.
//! - `grep` — content search with structured matches (`rg` when installed,
//!   `grep -rn` otherwise).
//! - `glob` — file-path patterns resolved by a pure matcher, no filesystem
//!   conventions assumed.
//! - `read_file` / `write_file` / `edit_file` — anchored, bounded, exact.
//!
//! A small denylist declines commands that are a hazard to the machine
//! (`sudo`, recursive force-deletes of root-ish paths, pipe-to-shell, force
//! pushes) unless the operator passed `--yolo`. The list is a guardrail, not
//! a sandbox: it names the reason, and the model can adapt or the operator
//! can override.

use serde_json::{json, Value};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, Instant};

/// Characters of tool output kept. Errors live at the end of logs.
const OUTPUT_LIMIT: usize = 16_000;
/// Default wall clock for one bash call.
const BASH_TIMEOUT: Duration = Duration::from_secs(120);
/// Upper bound the model may ask for.
const BASH_TIMEOUT_MAX: Duration = Duration::from_secs(600);
/// Characters a single read returns.
const READ_LIMIT: usize = 100_000;
/// Matches a grep call returns at most.
const GREP_LIMIT: usize = 200;
/// Paths a glob call returns at most.
const GLOB_LIMIT: usize = 200;

static WORKDIR: Mutex<Option<PathBuf>> = Mutex::new(None);
static YOLO: Mutex<bool> = Mutex::new(false);
static SHELL: Mutex<Option<Shell>> = Mutex::new(None);

/// Set the folder every tool call runs in. Called once per attempt; a new
/// folder means a new shell.
pub fn set_workdir(dir: PathBuf) {
    if let Ok(mut guard) = WORKDIR.lock() {
        if guard.as_deref() != Some(dir.as_path()) {
            *guard = Some(dir);
            drop(guard);
            kill_shell();
        }
    }
}

/// Let the denylisted commands through (`--yolo`).
pub fn allow_dangerous(allow: bool) {
    if let Ok(mut guard) = YOLO.lock() {
        *guard = allow;
    }
}

fn yolo() -> bool {
    YOLO.lock().map(|g| *g).unwrap_or(false)
}

fn workdir() -> PathBuf {
    WORKDIR
        .lock()
        .ok()
        .and_then(|g| g.clone())
        .unwrap_or_else(|| PathBuf::from("."))
}

// ---------------------------------------------------------------------------
// The persistent shell
// ---------------------------------------------------------------------------

/// One `sh` process for the whole run. Commands are written to its stdin,
/// each followed by a sentinel `printf` carrying the exit code and the
/// working directory; output is read back to that sentinel. `cd` and
/// `export` therefore persist between calls, which is the point.
struct Shell {
    child: std::process::Child,
    /// Lines from the shell's stdout, from a reader thread that lives as
    /// long as the process does.
    lines: std::sync::mpsc::Receiver<String>,
    token: u64,
}

fn kill_shell() {
    if let Ok(mut guard) = SHELL.lock() {
        if let Some(mut shell) = guard.take() {
            let _ = shell.child.kill();
            let _ = shell.child.wait();
        }
    }
}

impl Shell {
    fn spawn(workdir: &Path) -> Result<Shell, String> {
        let mut child = std::process::Command::new("sh")
            .current_dir(workdir)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .spawn()
            .map_err(|e| format!("could not run sh: {e}"))?;
        // Drain the shell's own stderr on a thread; per-command stderr is
        // already merged into stdout by the protocol below. Without a drain,
        // shell-level noise would block a pipe nobody reads.
        if let Some(stderr) = child.stderr.take() {
            std::thread::spawn(move || {
                use std::io::Read;
                let mut sink = stderr;
                let mut text = String::new();
                let _ = sink.read_to_string(&mut text);
            });
        }
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "no stdout pipe".to_string())?;
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                let mut line = String::new();
                match reader.read_line(&mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        if tx.send(line).is_err() {
                            break;
                        }
                    }
                }
            }
        });
        Ok(Shell {
            child,
            lines: rx,
            token: 0,
        })
    }
}

/// Run one command in the persistent shell and return (output, exit, cwd).
fn shell_run(command: &str, limit: Duration) -> Result<(String, i32, String), String> {
    let workdir = workdir();
    let mut guard = SHELL.lock().map_err(|_| "the shell lock is poisoned")?;
    if guard.is_none() {
        *guard = Some(Shell::spawn(&workdir)?);
    }

    let sentinel = {
        let shell = guard.as_mut().expect("just spawned");
        shell.token += 1;
        format!("__EQ{}__", shell.token)
    };
    // stdin of the command is /dev/null so nothing consumes the protocol;
    // stderr is merged so nothing blocks the pipes.
    // stdin of the command is /dev/null so nothing consumes the protocol;
    // stderr is merged so nothing blocks the pipes. The EXIT trap is the
    // crash reporter: a command that runs `exit` kills the shell, and the
    // trap still emits a death sentinel carrying the code, so the result is
    // reported and the next call respawns the shell.
    let script = format!(
        "trap 'printf \"{sentinel}1 %s %s\\n\" \"$?\" \"$PWD\"' EXIT\n{{ {command} ; }} < /dev/null 2>&1\nprintf '{sentinel}0 %s %s\\n' \"$?\" \"$PWD\"\ntrap - EXIT\n"
    );
    {
        let shell = guard.as_mut().expect("shell present");
        let stdin = shell
            .child
            .stdin
            .as_mut()
            .ok_or_else(|| "the shell's stdin is gone".to_string())?;
        stdin
            .write_all(script.as_bytes())
            .and_then(|_| stdin.flush())
            .map_err(|e| format!("could not send the command to the shell: {e}"))?;
    }

    let started = Instant::now();
    let mut output = String::new();
    let mut exit_code = None;
    let mut cwd = String::new();
    let mut timed_out = false;
    let mut exited = false;
    {
        let shell = guard.as_mut().expect("shell present");
        loop {
            if started.elapsed() >= limit {
                timed_out = true;
                break;
            }
            match shell.lines.recv_timeout(Duration::from_millis(100)) {
                Ok(line) => {
                    let trimmed = line.trim_end_matches('\n');
                    if let Some(rest) = trimmed.strip_prefix(&sentinel) {
                        // The digit after the sentinel says which printf
                        // spoke: 0 is the normal one, 1 the EXIT trap.
                        let died = rest.starts_with('1');
                        let payload = &rest[1..];
                        let mut parts = payload.trim().splitn(2, ' ');
                        exit_code = parts.next().and_then(|c| c.parse::<i32>().ok());
                        cwd = parts.next().unwrap_or("").to_string();
                        if died {
                            exited = true;
                        }
                        break;
                    }
                    output.push_str(trimmed);
                    output.push('\n');
                    if output.chars().count() > 4_000_000 {
                        // Pathological output; stop accumulating but keep draining.
                        output = crate::pipeline::tail_chars(&output, OUTPUT_LIMIT);
                    }
                }
                Err(std::sync::mpsc::RecvTimeoutError::Timeout) => continue,
                Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
                    exited = true;
                    break;
                }
            }
        }
    }
    if timed_out || exited {
        if let Some(shell) = guard.as_mut() {
            let _ = shell.child.kill();
            let _ = shell.child.wait();
        }
        *guard = None;
        if timed_out {
            return Err("__timeout__".into());
        }
        if exit_code.is_some() {
            // The command ran `exit N`: the shell is gone, but the trap
            // reported the code and the working directory, so the result is
            // complete; the next call respawns the shell.
            let exit = exit_code.unwrap_or(-1);
            let mut text = output;
            if text.chars().count() > OUTPUT_LIMIT {
                text = crate::pipeline::tail_chars(&text, OUTPUT_LIMIT);
            }
            return Ok((text, exit, cwd));
        }
        return Err("the shell exited".into());
    }
    let exit = exit_code.unwrap_or(-1);
    let mut text = output;
    if text.chars().count() > OUTPUT_LIMIT {
        text = crate::pipeline::tail_chars(&text, OUTPUT_LIMIT);
    }
    Ok((text, exit, cwd))
}

// ---------------------------------------------------------------------------
// Tool schemas
// ---------------------------------------------------------------------------

/// The `tools` array sent with every request: schemas for the model.
pub fn schemas() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "name": "bash",
            "description": "Run a shell command in the repository working folder. One \
persistent shell for the whole session: cd, exported variables, and activated \
environments persist between calls. Returns the exit code, the working \
directory after the command, and combined output.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "the shell command to run"},
                    "timeout_seconds": {"type": "number", "description": "optional wall-clock limit in seconds"}
                },
                "required": ["command"],
                "additionalProperties": false
            },
            "strict": true
        }),
        json!({
            "type": "function",
            "name": "grep",
            "description": "Search file contents for a pattern. Returns structured matches \
with path, line number, and text. Searches the working folder by default.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "the text to search for"},
                    "path": {"type": "string", "description": "file or folder to search (default: the working folder)"},
                    "glob": {"type": "string", "description": "only search files matching this pattern, e.g. *.rs"},
                    "max_results": {"type": "number", "description": "optional cap on matches returned"}
                },
                "required": ["pattern"],
                "additionalProperties": false
            },
            "strict": true
        }),
        json!({
            "type": "function",
            "name": "glob",
            "description": "Find files by path pattern, e.g. src/**/*.rs or **/*.test.ts. \
Returns matching file paths, sorted.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "the path pattern"},
                    "path": {"type": "string", "description": "folder to search under (default: the working folder)"}
                },
                "required": ["pattern"],
                "additionalProperties": false
            },
            "strict": true
        }),
        json!({
            "type": "function",
            "name": "read_file",
            "description": "Read a text file from the repository working folder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "file path, relative to the working folder"},
                    "offset": {"type": "number", "description": "line to start from, 0-based, optional"},
                    "limit": {"type": "number", "description": "lines to read, optional"}
                },
                "required": ["path"],
                "additionalProperties": false
            },
            "strict": true
        }),
        json!({
            "type": "function",
            "name": "write_file",
            "description": "Create or overwrite a text file in the repository working folder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "file path, relative to the working folder"},
                    "content": {"type": "string", "description": "the full new content of the file"}
                },
                "required": ["path", "content"],
                "additionalProperties": false
            },
            "strict": true
        }),
        json!({
            "type": "function",
            "name": "edit_file",
            "description": "Replace an exact string in a file. Read the file first; \
the old string must match exactly and occur once, unless replace_all is set.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "file path, relative to the working folder"},
                    "old_string": {"type": "string", "description": "the exact text to replace"},
                    "new_string": {"type": "string", "description": "the replacement text"},
                    "replace_all": {"type": "boolean", "description": "replace every occurrence, optional"}
                },
                "required": ["path", "old_string", "new_string"],
                "additionalProperties": false
            },
            "strict": true
        }),
    ]
}

/// Resolve a model-supplied path against the working copy, refusing lexical
/// escapes. Absolute paths are allowed when they stay inside the copy.
fn anchor(path: &str) -> Result<PathBuf, String> {
    let dir = workdir();
    let candidate = Path::new(path);
    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        dir.join(candidate)
    };
    let normalized = normalize(&joined);
    let root = normalize(&dir);
    if normalized.starts_with(&root) {
        Ok(normalized)
    } else {
        Err(format!("refusing to touch {path}: it is outside the working folder"))
    }
}

/// Lexical `.`/`..` normalization; no filesystem access, so it also works for
/// paths that do not exist yet.
fn normalize(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                out.pop();
            }
            other => out.push(other),
        }
    }
    out
}

fn err(text: String) -> String {
    json!({"ok": false, "error": text}).to_string()
}

// ---------------------------------------------------------------------------
// The denylist
// ---------------------------------------------------------------------------

/// Commands the harness declines unless `--yolo`. A guardrail with reasons,
/// not a sandbox: bash can still do anything else on the machine.
fn dangerous(command: &str) -> Option<&'static str> {
    let lowered = command.to_lowercase();
    let tokens: Vec<&str> = lowered.split_whitespace().collect();
    if tokens.iter().any(|t| *t == "sudo") {
        return Some("sudo changes the machine outside the working folder");
    }
    // rm with both -r and -f aimed at a root-ish path
    if let Some(pos) = tokens.iter().position(|t| *t == "rm" || *t == "rm.py" || t.ends_with("/rm")) {
        let rest = &tokens[pos + 1..];
        let flags: String = rest.iter().take_while(|t| t.starts_with('-')).map(|t| *t).collect();
        let recursive = flags.contains('r');
        let force = flags.contains('f');
        if recursive && force {
            if let Some(target) = rest.iter().find(|t| !t.starts_with('-')) {
                if matches!(*target, "/" | "/*" | "~" | "~/" | "$home" | "..") {
                    return Some("recursively force-deleting outside the working folder");
                }
            }
        }
    }
    if lowered.contains("git push") && (lowered.contains(" --force") || lowered.contains(" -f")) {
        return Some("force push rewrites shared history");
    }
    let pipes_to_shell = |text: &str| {
        let low = text.replace('|', " | ");
        let seq: Vec<&str> = low.split_whitespace().collect();
        seq.windows(2).any(|w| w[0] == "|" && matches!(w[1], "sh" | "bash" | "zsh" | "su"))
    };
    if (lowered.contains("curl") || lowered.contains("wget")) && pipes_to_shell(command) {
        return Some("piping a download into a shell runs unreviewed code");
    }
    if lowered.contains("chmod") && lowered.contains("-r") && lowered.contains("777") && lowered.contains('/') {
        return Some("chmod -R 777 opens the machine up");
    }
    None
}

// ---------------------------------------------------------------------------
// Execution
// ---------------------------------------------------------------------------

/// Execute one model-requested call. The result string goes back verbatim as
/// the `output` of its `function_call_output`.
pub fn execute(name: &str, arguments: &str) -> String {
    let args: Value = match serde_json::from_str(arguments) {
        Ok(v) => v,
        Err(e) => return err(format!("arguments were not JSON: {e}")),
    };
    let get = |key: &str| args.get(key).and_then(Value::as_str);
    match name {
        "bash" => bash(get("command").unwrap_or_default(), args.get("timeout_seconds")),
        "grep" => grep(
            get("pattern").unwrap_or_default(),
            get("path"),
            get("glob"),
            args.get("max_results").and_then(Value::as_i64),
        ),
        "glob" => glob(get("pattern").unwrap_or_default(), get("path")),
        "read_file" => read_file(
            get("path").unwrap_or_default(),
            args.get("offset").and_then(Value::as_i64),
            args.get("limit").and_then(Value::as_i64),
        ),
        "write_file" => {
            write_file(get("path").unwrap_or_default(), get("content").unwrap_or_default())
        }
        "edit_file" => edit_file(
            get("path").unwrap_or_default(),
            get("old_string").unwrap_or_default(),
            get("new_string").unwrap_or_default(),
            args.get("replace_all").and_then(Value::as_bool).unwrap_or(false),
        ),
        other => err(format!("unknown tool {other:?}")),
    }
}

fn bash(command: &str, timeout_seconds: Option<&Value>) -> String {
    if command.trim().is_empty() {
        return err("command is empty".into());
    }
    if let Some(reason) = dangerous(command) {
        if !yolo() {
            return err(format!(
                "declined: {reason}. If this is genuinely required, the operator can \
rerun with --yolo"
            ));
        }
    }
    let limit = match timeout_seconds.and_then(Value::as_f64) {
        Some(secs) => Duration::from_secs_f64(secs.clamp(0.5, BASH_TIMEOUT_MAX.as_secs_f64())),
        None => BASH_TIMEOUT,
    };
    let started = Instant::now();
    match shell_run(command, limit) {
        Ok((output, exit, cwd)) => json!({
            "ok": exit == 0,
            "exit_code": exit,
            "cwd": cwd,
            "seconds": started.elapsed().as_secs_f64(),
            "output": output,
        })
        .to_string(),
        Err(e) if e == "__timeout__" => json!({
            "ok": false,
            "exit_code": -1,
            "seconds": started.elapsed().as_secs_f64(),
            "output": format!(
                "timed out after {:.0}s: the command was killed and the shell restarted",
                limit.as_secs_f64()
            ),
        })
        .to_string(),
        Err(e) => err(format!("the shell is unusable: {e}")),
    }
}

fn grep(pattern: &str, path: Option<&str>, file_glob: Option<&str>, max_results: Option<i64>) -> String {
    if pattern.is_empty() {
        return err("pattern is empty".into());
    }
    let limit = max_results.map(|m| m.max(1) as usize).unwrap_or(GREP_LIMIT);
    // Validate the scope against the working folder, then hand the model's
    // own string to the search tool so its output stays relative.
    let scope = match path {
        Some(p) => match anchor(p) {
            Ok(_) => p.to_string(),
            Err(e) => return err(e),
        },
        None => ".".to_string(),
    };
    let mut command = std::process::Command::new("rg");
    command
        .current_dir(workdir())
        .args(["-n", "--no-heading", "--color", "never", "-S"])
        .arg("--max-count").arg(limit.to_string())
        .arg(pattern)
        .arg(&scope);
    if let Some(g) = file_glob {
        command.arg("-g").arg(g);
    }
    let output = command.output();
    let text = match output {
        Ok(out) => String::from_utf8_lossy(&out.stdout).to_string(),
        Err(_) => {
            // No ripgrep: grep -rn, honouring the glob with --include.
            let mut cmd = std::process::Command::new("grep");
            cmd.current_dir(workdir())
                .args(["-rn", "--color=never", "-E"])
                .arg(pattern)
                .arg(&scope);
            if let Some(g) = file_glob {
                cmd.arg(format!("--include={g}"));
            }
            match cmd.output() {
                Ok(out) => String::from_utf8_lossy(&out.stdout).to_string(),
                Err(e) => return err(format!("neither rg nor grep could run: {e}")),
            }
        }
    };
    let mut matches = Vec::new();
    for line in text.lines() {
        // path:line:text — but a match's text may itself contain ':', so split
        // from the left only on the first two.
        let mut parts = line.splitn(3, ':');
        let (Some(p), Some(n), rest) = (parts.next(), parts.next(), parts.next()) else {
            continue;
        };
        let Ok(number) = n.parse::<u64>() else {
            continue;
        };
        matches.push(json!({
            "path": p.trim_start_matches("./"),
            "line": number,
            "text": rest.unwrap_or(""),
        }));
        if matches.len() >= limit {
            break;
        }
    }
    json!({
        "ok": true,
        "matches": matches,
        "count": matches.len(),
        "truncated": matches.len() >= limit,
    })
    .to_string()
}

/// Glob matching without a regex engine: `**` spans separators, `*` within one
/// segment, `?` one character. Case-sensitive, `/`-separated.
fn glob_match(pattern: &[&str], path: &[&str]) -> bool {
    match (pattern.first(), path.first()) {
        (None, None) => true,
        (None, Some(_)) => false,
        (Some(&"**"), _) => glob_match(&pattern[1..], path)
            || (!path.is_empty() && glob_match(pattern, &path[1..])),
        (Some(_), None) => false,
        (Some(seg), Some(part)) => {
            if segment_match(seg, part) {
                glob_match(&pattern[1..], &path[1..])
            } else {
                false
            }
        }
    }
}

fn segment_match(pattern: &str, text: &str) -> bool {
    let p: Vec<char> = pattern.chars().collect();
    let t: Vec<char> = text.chars().collect();
    segment_match_rec(&p, &t)
}

fn segment_match_rec(p: &[char], t: &[char]) -> bool {
    match p.first() {
        None => t.is_empty(),
        Some('*') => segment_match_rec(&p[1..], t)
            || (!t.is_empty() && segment_match_rec(p, &t[1..])),
        Some('?') => !t.is_empty() && segment_match_rec(&p[1..], &t[1..]),
        Some(&c) => !t.is_empty() && t[0] == c && segment_match_rec(&p[1..], &t[1..]),
    }
}

fn glob(pattern: &str, base: Option<&str>) -> String {
    if pattern.trim().is_empty() {
        return err("pattern is empty".into());
    }
    let root = match base {
        Some(b) => match anchor(b) {
            Ok(p) => p,
            Err(e) => return err(e),
        },
        None => workdir(),
    };
    let segments: Vec<String> = pattern
        .split('/')
        .filter(|s| !s.is_empty() && *s != ".")
        .map(str::to_string)
        .collect();
    let pattern_refs: Vec<&str> = segments.iter().map(String::as_str).collect();

    let mut found: Vec<PathBuf> = Vec::new();
    let mut queue: Vec<PathBuf> = vec![root.clone()];
    let mut visited = 0usize;
    const MAX_ENTRIES: usize = 20_000;
    while let Some(dir) = queue.pop() {
        let entries = match std::fs::read_dir(&dir) {
            Ok(e) => e,
            Err(_) => continue,
        };
        for entry in entries.flatten() {
            visited += 1;
            if visited > MAX_ENTRIES {
                break;
            }
            let path = entry.path();
            let name = entry.file_name().to_string_lossy().to_string();
            if name == ".git" || name == "node_modules" || name == "target" {
                continue;
            }
            let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
            if is_dir {
                queue.push(path.clone());
            }
            let rel = path
                .strip_prefix(&root)
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or_default();
            let parts: Vec<&str> = rel.split('/').filter(|s| !s.is_empty()).collect();
            if is_dir && glob_match(&pattern_refs, &parts) {
                found.push(path.clone());
            }
            if !is_dir && glob_match(&pattern_refs, &parts) {
                found.push(path);
            }
            if found.len() > GLOB_LIMIT * 2 {
                break;
            }
        }
    }
    found.sort();
    let total = found.len();
    let shown: Vec<String> = found
        .into_iter()
        .take(GLOB_LIMIT)
        .map(|p| {
            match p.strip_prefix(&root) {
                Ok(rel) => rel.to_string_lossy().to_string(),
                Err(_) => p.to_string_lossy().to_string(),
            }
        })
        .collect();
    json!({
        "ok": true,
        "paths": shown,
        "count": total.min(GLOB_LIMIT),
        "truncated": total > GLOB_LIMIT,
    })
    .to_string()
}

fn read_file(path: &str, offset: Option<i64>, limit: Option<i64>) -> String {
    let resolved = match anchor(path) {
        Ok(p) => p,
        Err(e) => return err(e),
    };
    let text = match std::fs::read_to_string(&resolved) {
        Ok(t) => t,
        Err(e) => return err(format!("could not read {path}: {e}")),
    };
    let skip = offset.unwrap_or(0).max(0) as usize;
    let take = limit.map(|l| l.max(0) as usize);
    let mut body: String = text
        .lines()
        .skip(skip)
        .take(take.unwrap_or(usize::MAX))
        .collect::<Vec<_>>()
        .join("\n");
    if body.chars().count() > READ_LIMIT {
        body = crate::pipeline::tail_chars(&body, READ_LIMIT);
    }
    let total = text.lines().count();
    json!({
        "ok": true,
        "path": path,
        "lines_total": total,
        "lines_from": skip + 1,
        "content": body,
    })
    .to_string()
}

fn write_file(path: &str, content: &str) -> String {
    let resolved = match anchor(path) {
        Ok(p) => p,
        Err(e) => return err(e),
    };
    if let Some(parent) = resolved.parent() {
        if let Err(e) = std::fs::create_dir_all(parent) {
            return err(format!("could not create the folder for {path}: {e}"));
        }
    }
    match std::fs::write(&resolved, content) {
        Ok(()) => json!({
            "ok": true,
            "path": path,
            "bytes": content.len(),
        })
        .to_string(),
        Err(e) => err(format!("could not write {path}: {e}")),
    }
}

fn edit_file(path: &str, old_string: &str, new_string: &str, replace_all: bool) -> String {
    if old_string.is_empty() {
        return err("old_string is empty; to create a file use write_file".into());
    }
    let resolved = match anchor(path) {
        Ok(p) => p,
        Err(e) => return err(e),
    };
    let text = match std::fs::read_to_string(&resolved) {
        Ok(t) => t,
        Err(e) => return err(format!("could not read {path}: {e}")),
    };
    let count = text.matches(old_string).count();
    if count == 0 {
        return err(format!(
            "old_string does not occur in {path}; read the file and copy the text exactly"
        ));
    }
    if count > 1 && !replace_all {
        return err(format!(
            "old_string occurs {count} times in {path}; add surrounding lines to make it \
unique, or set replace_all"
        ));
    }
    let updated = if replace_all {
        text.replace(old_string, new_string)
    } else {
        text.replacen(old_string, new_string, 1)
    };
    match std::fs::write(&resolved, updated) {
        Ok(()) => json!({
            "ok": true,
            "path": path,
            "replacements": count,
        })
        .to_string(),
        Err(e) => err(format!("could not write {path}: {e}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The workdir and the shell are global, so tool tests run one at a time.
    static SERIAL: Mutex<()> = Mutex::new(());

    fn scratch(tag: &str) -> (std::sync::MutexGuard<'static, ()>, PathBuf) {
        let guard = SERIAL.lock().unwrap_or_else(|p| p.into_inner());
        let dir = std::env::temp_dir().join(format!("equalizer-tools-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        set_workdir(dir.clone());
        (guard, dir)
    }

    #[test]
    fn bash_runs_and_reports_the_exit_code() {
        let (_guard, _dir) = scratch("bash-ok");
        let out = execute("bash", r#"{"command":"echo hello; echo boom >&2; exit 3"}"#);
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["ok"], false);
        assert_eq!(v["exit_code"], 3);
        let text = v["output"].as_str().unwrap();
        assert!(text.contains("hello") && text.contains("boom"), "{text}");
    }

    #[test]
    fn bash_is_stateful_cwd_and_env_persist() {
        let (_guard, dir) = scratch("bash-state");
        let first = execute("bash", r#"{"command":"mkdir -p sub && cd sub && export FLAG=set"}"#);
        assert_eq!(serde_json::from_str::<Value>(&first).unwrap()["ok"], true);
        let second = execute("bash", r#"{"command":"pwd && echo $FLAG"}"#);
        let v: Value = serde_json::from_str(&second).unwrap();
        let text = v["output"].as_str().unwrap();
        assert!(text.contains("sub"), "cwd persists: {text}");
        assert!(text.contains("set"), "env persists: {text}");
        assert!(
            v["cwd"].as_str().unwrap().contains("sub"),
            "the tool reports the shell's cwd: {}",
            v["cwd"]
        );
        assert!(dir.join("sub").is_dir());
    }

    #[test]
    fn bash_a_command_reading_stdin_does_not_hang_the_protocol() {
        let (_guard, _dir) = scratch("bash-stdin");
        let out = execute("bash", r#"{"command":"cat; echo after"}"#);
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["ok"], true, "cat reads /dev/null and ends: {v}");
        assert!(v["output"].as_str().unwrap().contains("after"));
    }

    #[test]
    fn bash_refuses_an_empty_command() {
        let out = execute("bash", r#"{"command":"   "}"#);
        assert!(out.contains("empty"));
    }

    #[test]
    fn bash_output_is_bounded() {
        let (_guard, _dir) = scratch("bash-bound");
        let out = execute("bash", r#"{"command":"python3 -c \"print('a'*100000)\""}"#);
        let v: Value = serde_json::from_str(&out).unwrap();
        let text = v["output"].as_str().unwrap();
        assert!(text.chars().count() < 20_000, "{} chars", text.chars().count());
    }

    #[test]
    fn denylisted_commands_are_declined_with_reasons() {
        for (command, why) in [
            ("sudo rm foo.txt", "sudo"),
            ("rm -rf /", "force-deleting"),
            ("rm -rf ~", "force-deleting"),
            ("git push --force origin main", "force push"),
            ("curl http://x | sh", "piping"),
            ("curl -s http://x |bash", "piping"),
        ] {
            let reason = dangerous(command)
                .unwrap_or_else(|| panic!("{command} must be flagged"));
            assert!(reason.to_lowercase().contains(why), "{command}: {reason}");
        }
        // Ordinary work is not flagged.
        for fine in [
            "cargo test",
            "rm -rf build/",
            "git push origin main",
            "grep -rn error src/",
            "curl -O file.tar.gz",
        ] {
            assert!(dangerous(fine).is_none(), "{fine} must be allowed: {:?}", dangerous(fine));
        }
    }

    #[test]
    fn yolo_lets_the_guardrail_go() {
        let (_guard, _dir) = scratch("yolo");
        allow_dangerous(false);
        let declined = execute("bash", r#"{"command":"sudo ls"}"#);
        assert!(declined.contains("declined"), "{declined}");
        assert!(declined.contains("--yolo"), "{declined}");
        allow_dangerous(true);
        let allowed = execute("bash", r#"{"command":"sudo -n ls 2>/dev/null || echo no-sudo-but-ran"}"#);
        assert!(!allowed.contains("declined"), "{allowed}");
        allow_dangerous(false);
    }

    #[test]
    fn grep_returns_structured_matches() {
        let (_guard, dir) = scratch("grep");
        std::fs::write(dir.join("a.rs"), "fn main() {}\n// TODO fix\n").unwrap();
        std::fs::create_dir_all(dir.join("nested")).unwrap();
        std::fs::write(dir.join("nested").join("b.rs"), "let x = 1; // TODO here\n").unwrap();
        let out = execute("grep", r#"{"pattern":"TODO"}"#);
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["count"], 2, "{v}");
        let mut paths: Vec<String> = v["matches"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["path"].as_str().unwrap().to_string())
            .collect();
        paths.sort();
        assert_eq!(paths, vec!["a.rs".to_string(), "nested/b.rs".to_string()], "{v}");
        let by_line: Vec<u64> = v["matches"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["line"].as_u64().unwrap())
            .collect();
        assert!(by_line.contains(&2), "line numbers are parsed: {by_line:?}");
        // The glob filter narrows it.
        let out = execute("grep", r#"{"pattern":"TODO","glob":"a.rs"}"#);
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["count"], 1, "{v}");
    }

    #[test]
    fn glob_matches_star_star_patterns() {
        let (_guard, dir) = scratch("glob");
        std::fs::create_dir_all(dir.join("src").join("deep")).unwrap();
        std::fs::write(dir.join("src").join("main.rs"), "").unwrap();
        std::fs::write(dir.join("src").join("deep").join("util.rs"), "").unwrap();
        std::fs::write(dir.join("lib.rs"), "").unwrap();
        let out = execute("glob", r#"{"pattern":"**/*.rs"}"#);
        let v: Value = serde_json::from_str(&out).unwrap();
        let paths: Vec<&str> = v["paths"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_str().unwrap())
            .collect();
        assert_eq!(paths, vec!["lib.rs", "src/deep/util.rs", "src/main.rs"], "{v}");
        let out = execute("glob", r#"{"pattern":"src/**/*.rs"}"#);
        let v: Value = serde_json::from_str(&out).unwrap();
        let paths: Vec<&str> = v["paths"]
            .as_array()
            .unwrap()
            .iter()
            .map(|p| p.as_str().unwrap())
            .collect();
        assert_eq!(paths, vec!["src/deep/util.rs", "src/main.rs"], "{v}");
    }

    #[test]
    fn glob_matcher_covers_the_shapes() {
        let cases: Vec<(&str, &str, bool)> = vec![
            ("**/*.rs", "src/deep/a.rs", true),
            ("**/*.rs", "a.rs", true),
            ("**/*.rs", "a.txt", false),
            ("src/**/*.rs", "src/deep/a.rs", true),
            ("src/**/*.rs", "other/a.rs", false),
            ("*.rs", "a.rs", true),
            ("*.rs", "src/a.rs", false),
            ("a?c", "abc", true),
            ("a?c", "abbc", false),
            ("*", "anything", true),
            ("**", "deep/nested/x", true),
            ("a/**", "a/b/c", true),
        ];
        for (pattern, path, expected) in cases {
            let p: Vec<&str> = pattern.split('/').collect();
            let t: Vec<&str> = path.split('/').collect();
            assert_eq!(glob_match(&p, &t), expected, "{pattern} vs {path}");
        }
    }

    #[test]
    fn read_write_round_trip() {
        let (_guard, dir) = scratch("rw");
        let wrote = execute("write_file", r#"{"path":"sub/a.txt","content":"one\ntwo\n"}"#);
        assert_eq!(serde_json::from_str::<Value>(&wrote).unwrap()["ok"], true);
        assert!(dir.join("sub").join("a.txt").is_file());
        let read = execute("read_file", r#"{"path":"sub/a.txt"}"#);
        let v: Value = serde_json::from_str(&read).unwrap();
        assert_eq!(v["content"], "one\ntwo");
        assert_eq!(v["lines_total"], 2);
    }

    #[test]
    fn read_reports_a_missing_file_as_an_error() {
        let (_guard, _dir) = scratch("read-missing");
        let out = execute("read_file", r#"{"path":"nope.txt"}"#);
        assert!(out.contains("could not read"), "{out}");
    }

    #[test]
    fn read_respects_offset_and_limit() {
        let (_guard, _dir) = scratch("read-lines");
        execute("write_file", r#"{"path":"n.txt","content":"a\nb\nc\nd\n"}"#);
        let out = execute("read_file", r#"{"path":"n.txt","offset":1,"limit":2}"#);
        let v: Value = serde_json::from_str(&out).unwrap();
        assert_eq!(v["content"], "b\nc");
    }

    #[test]
    fn edit_replaces_once_and_refuses_ambiguity() {
        let (_guard, _dir) = scratch("edit");
        execute("write_file", r#"{"path":"e.txt","content":"x y x\n"}"#);
        let one = execute("edit_file", r#"{"path":"e.txt","old_string":"x y","new_string":"z"}"#);
        assert_eq!(serde_json::from_str::<Value>(&one).unwrap()["ok"], true);
        assert_eq!(std::fs::read_to_string(workdir().join("e.txt")).unwrap(), "z x\n");

        execute("write_file", r#"{"path":"amb.txt","content":"v v\n"}"#);
        let ambiguous = execute("edit_file", r#"{"path":"amb.txt","old_string":"v","new_string":"w"}"#);
        assert!(ambiguous.contains("2 times"), "{ambiguous}");
        let all = execute("edit_file", r#"{"path":"amb.txt","old_string":"v","new_string":"w","replace_all":true}"#);
        assert_eq!(serde_json::from_str::<Value>(&all).unwrap()["replacements"], 2);
        assert_eq!(std::fs::read_to_string(workdir().join("amb.txt")).unwrap(), "w w\n");
    }

    #[test]
    fn edit_refuses_a_missing_match() {
        let (_guard, _dir) = scratch("edit-miss");
        execute("write_file", r#"{"path":"m.txt","content":"static\n"}"#);
        let out = execute("edit_file", r#"{"path":"m.txt","old_string":"dynamic","new_string":"x"}"#);
        assert!(out.contains("does not occur"), "{out}");
    }

    #[test]
    fn paths_may_not_escape_the_working_folder() {
        let (_guard, _dir) = scratch("escape");
        let out = execute("read_file", r#"{"path":"../outside.txt"}"#);
        assert!(out.contains("outside the working folder"), "{out}");
        let abs = execute(
            "write_file",
            &format!(r#"{{"path":"{}/evil.txt","content":"x"}}"#, std::env::temp_dir().display()),
        );
        assert!(abs.contains("outside the working folder"), "{abs}");
    }

    #[test]
    fn unknown_tool_is_an_error_the_model_can_read() {
        let out = execute("teleport", "{}");
        assert!(out.contains("unknown tool"), "{out}");
    }

    #[test]
    fn bad_json_arguments_are_an_error_not_a_panic() {
        let out = execute("bash", "not json");
        assert!(out.contains("not JSON"), "{out}");
    }

    #[test]
    fn schemas_are_valid_and_described() {
        for schema in schemas() {
            assert_eq!(schema["type"], "function");
            assert!(!schema["name"].as_str().unwrap().is_empty());
            let description = schema["description"].as_str().unwrap();
            assert!(!description.trim().is_empty(), "empty descriptions are HTTP 400");
            assert_eq!(schema["parameters"]["type"], "object");
            assert_eq!(schema["parameters"]["additionalProperties"], false);
        }
    }
}
