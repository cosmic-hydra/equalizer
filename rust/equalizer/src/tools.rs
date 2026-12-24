//! The local tools the agent may call.
//!
//! The Agent API never executes a custom function — the caller does. These are
//! Equalizer's: a shell in the working copy, and read/write/edit on its files.
//! The schemas are what the model sees; `execute` is what runs. Every result is
//! a JSON object stringified into the documented `function_call_output`.
//!
//! Paths are anchored to the working copy — convenience, not a security
//! boundary: the `bash` tool can reach the whole machine, which is the point
//! of a harness on a real checkout.

use serde_json::{json, Value};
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

static WORKDIR: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Set the folder every tool call runs in. Called once per attempt.
pub fn set_workdir(dir: PathBuf) {
    if let Ok(mut guard) = WORKDIR.lock() {
        *guard = Some(dir);
    }
}

fn workdir() -> PathBuf {
    WORKDIR
        .lock()
        .ok()
        .and_then(|g| g.clone())
        .unwrap_or_else(|| PathBuf::from("."))
}

/// The `tools` array sent with every request: schemas for the model.
pub fn schemas() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "name": "bash",
            "description": "Run a shell command in the repository working folder. \
Returns the exit code and the command's combined output. Use it to inspect, \
build, and test; prefer the file tools for edits.",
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
        Err(format!(
            "refusing to touch {path}: it is outside the working folder"
        ))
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
        "read_file" => read_file(
            get("path").unwrap_or_default(),
            args.get("offset").and_then(Value::as_i64),
            args.get("limit").and_then(Value::as_i64),
        ),
        "write_file" => write_file(get("path").unwrap_or_default(), get("content").unwrap_or_default()),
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
    let limit = match timeout_seconds.and_then(Value::as_f64) {
        Some(secs) => Duration::from_secs_f64(secs.clamp(0.5, BASH_TIMEOUT_MAX.as_secs_f64())),
        None => BASH_TIMEOUT,
    };
    let mut child = match std::process::Command::new("sh")
        .arg("-c")
        .arg(command)
        .current_dir(workdir())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => return err(format!("could not run sh: {e}")),
    };
    // Drain both pipes on their own threads: a child can write more than a
    // pipe holds, and a full pipe would block it until our timeout.
    let mut readers: Vec<std::thread::JoinHandle<String>> = Vec::new();
    if let Some(stdout) = child.stdout.take() {
        readers.push(std::thread::spawn(move || {
            use std::io::Read;
            let mut stdout = stdout;
            let mut text = String::new();
            let _ = stdout.read_to_string(&mut text);
            text
        }));
    }
    if let Some(stderr) = child.stderr.take() {
        readers.push(std::thread::spawn(move || {
            use std::io::Read;
            let mut stderr = stderr;
            let mut text = String::new();
            let _ = stderr.read_to_string(&mut text);
            text
        }));
    }
    let started = Instant::now();
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let mut text = String::new();
                for reader in readers {
                    if let Ok(part) = reader.join() {
                        text.push_str(&part);
                    }
                }
                return json!({
                    "ok": status.success(),
                    "exit_code": status.code().unwrap_or(-1),
                    "seconds": started.elapsed().as_secs_f64(),
                    "output": crate::pipeline::tail_chars(&text, OUTPUT_LIMIT),
                })
                .to_string();
            }
            Ok(None) if started.elapsed() >= limit => {
                let _ = child.kill();
                let _ = child.wait();
                let mut text = String::new();
                for reader in readers {
                    if let Ok(part) = reader.join() {
                        text.push_str(&part);
                    }
                }
                return json!({
                    "ok": false,
                    "exit_code": -1,
                    "seconds": started.elapsed().as_secs_f64(),
                    "output": format!(
                        "timed out after {:.0}s: the command was killed\n{}",
                        limit.as_secs_f64(),
                        crate::pipeline::tail_chars(&text, OUTPUT_LIMIT),
                    ),
                })
                .to_string();
            }
            Ok(None) => std::thread::sleep(Duration::from_millis(50)),
            Err(e) => return err(format!("wait failed: {e}")),
        }
    }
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

    /// The workdir is a global, so tool tests run one at a time.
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
    fn read_write_round_trip() {
        let (_guard, dir) = scratch("rw");
        let wrote = execute("write_file", r#"{"path":"sub/a.txt","content":"one\ntwo\n"}"#);
        assert_eq!(serde_json::from_str::<Value>(&wrote).unwrap()["ok"], true);
        assert!(dir.join("sub/a.txt").is_file());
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
        let abs = execute("write_file", &format!(r#"{{"path":"{}/evil.txt","content":"x"}}"#, std::env::temp_dir().display()));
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
