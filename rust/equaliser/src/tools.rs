//! The action space (the "ACI": agent-computer interface).
//!
//! Every tool is deliberately narrow and refuses ambiguous input. This follows
//! SWE-agent's finding that a small, well-guarded action space beats letting a
//! model write shell for everything: an edit that must match exactly once
//! cannot silently patch the wrong place, and a path that resolves outside the
//! workspace is refused rather than obeyed.

use serde_json::Value;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

pub const MAX_OBSERVATION: usize = 8_000;

/// What the agent is permitted to do this session.
#[derive(Clone, Copy)]
pub struct Policy {
    pub allow_edits: bool,
    pub allow_bash: bool,
}

impl Policy {
    pub fn for_mode(mode: &str, allow_bash_flag: bool) -> Self {
        match mode {
            "plan" => Policy {
                allow_edits: false,
                allow_bash: false,
            },
            "yolo" => Policy {
                allow_edits: true,
                allow_bash: true,
            },
            _ => Policy {
                allow_edits: true,
                allow_bash: allow_bash_flag,
            },
        }
    }
}

pub struct ToolResult {
    pub observation: String,
    pub finished: bool,
}

impl ToolResult {
    fn ok(text: impl Into<String>) -> Self {
        ToolResult {
            observation: clamp(text.into()),
            finished: false,
        }
    }
    fn err(text: impl Into<String>) -> Self {
        ToolResult {
            observation: format!("ERROR: {}", clamp(text.into())),
            finished: false,
        }
    }
}

fn clamp(s: String) -> String {
    let total = s.chars().count();
    if total <= MAX_OBSERVATION {
        return s;
    }
    let head: String = s.chars().take(MAX_OBSERVATION * 3 / 4).collect();
    let tail: String = s.chars().skip(total - MAX_OBSERVATION / 4).collect();
    format!("{head}\n... [{total} chars total, middle omitted] ...\n{tail}")
}

/// Lexically normalise, then refuse anything that leaves the workspace.
pub fn resolve(cwd: &Path, raw: &str) -> Result<PathBuf, String> {
    if raw.trim().is_empty() {
        return Err("empty path".into());
    }
    let candidate = Path::new(raw);
    let joined = if candidate.is_absolute() {
        candidate.to_path_buf()
    } else {
        cwd.join(candidate)
    };
    let mut normal = PathBuf::new();
    for comp in joined.components() {
        match comp {
            Component::ParentDir => {
                normal.pop();
            }
            Component::CurDir => {}
            other => normal.push(other.as_os_str()),
        }
    }
    let root = cwd.canonicalize().unwrap_or_else(|_| cwd.to_path_buf());
    if !(normal.starts_with(&root) || normal.starts_with(cwd)) {
        return Err(format!(
            "refusing to touch {raw}: it resolves outside the workspace ({})",
            root.display()
        ));
    }
    Ok(normal)
}

fn read_text(path: &Path) -> Result<String, String> {
    let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut buf = String::new();
    file.read_to_string(&mut buf)
        .map_err(|e| format!("{}: not readable as UTF-8 text ({e})", path.display()))?;
    Ok(buf)
}

fn numbered(text: &str, start: usize, end: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    let total = lines.len();
    let from = start.max(1);
    let to = end.min(total).max(from.min(total));
    let mut out = String::new();
    for i in from..=to {
        out.push_str(&format!("{:>6}\t{}\n", i, lines[i - 1]));
    }
    if to < total {
        out.push_str(&format!("... {total} lines total\n"));
    }
    out
}

// ---------------------------------------------------------------------------
// Shell guard
// ---------------------------------------------------------------------------

/// Catastrophic commands, refused in every mode.
const DENY: &[&str] = &[
    "sudo ",
    "shutdown",
    "reboot",
    "halt ",
    "mkfs",
    "dd if=",
    "diskutil erase",
    "launchctl unload",
    "chmod -r 777 /",
    "chmod 777 /",
    ":(){",
    "> /dev/sd",
    "> /dev/disk",
    "> /etc/",
    "curl | sh",
    "curl|sh",
    "wget | sh",
];

/// Directories whose contents are never the agent's business. Checked as
/// substrings so a path, a redirect or a pipe is caught the same way.
const SECRETS: &[&str] = &[
    ".ssh",
    ".aws",
    ".gnupg",
    "keychain",
    "id_rsa",
    "id_ed25519",
    "netrc",
    "credentials",
];

/// Filesystem roots whose recursive deletion is never the agent's call.
const PROTECTED_ROOTS: &[&str] = &[
    "/",
    "/*",
    "/etc",
    "/usr",
    "/bin",
    "/sbin",
    "/var",
    "/System",
    "/Library",
    "/Applications",
    "/Users",
    "/private",
    "~",
    "$HOME",
    "*",
];

/// `rm -rf` is judged by its *target*, not by a prefix.
///
/// A substring rule ("rm -rf /") also blocks `rm -rf /tmp/build`, which is
/// ordinary work; a rule that only blocks the literal root misses
/// `rm -rf /etc`. So the target is parsed and compared against the roots that
/// actually matter.
fn check_rm(cmd: &str) -> Result<(), String> {
    for flag in ["rm -rf", "rm -fr", "rm -r -f", "rm -f -r"] {
        let mut rest = cmd;
        while let Some(pos) = rest.find(flag) {
            let after = rest[pos + flag.len()..].trim_start();
            let target = after.split_whitespace().next().unwrap_or("");
            let cleaned = target.trim_matches(|c| c == '\'' || c == '"');
            if PROTECTED_ROOTS.contains(&cleaned) {
                return Err(format!(
                    "refused: recursively deleting {cleaned:?} is not something an agent should do.                      Run it yourself if you mean it."
                ));
            }
            rest = &rest[pos + flag.len()..];
        }
    }
    Ok(())
}

pub fn check_bash(cmd: &str) -> Result<(), String> {
    check_rm(cmd)?;
    let lower = cmd.to_lowercase();
    for pattern in DENY {
        if lower.contains(pattern) {
            return Err(format!(
                "refused: {cmd:?} matches the deny-list pattern {pattern:?}. \
                 Run it yourself if you mean it."
            ));
        }
    }
    for marker in SECRETS {
        if lower.contains(marker) {
            return Err(format!(
                "refused: {cmd:?} reaches for {marker:?}. Key material and \
                 credentials are out of scope for the agent."
            ));
        }
    }
    Ok(())
}

fn run_bash(cwd: &Path, cmd: &str, timeout_secs: u64) -> Result<String, String> {
    check_bash(cmd)?;
    let mut child = Command::new("sh")
        .arg("-c")
        .arg(cmd)
        .current_dir(cwd)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot spawn shell: {e}"))?;

    let deadline = Instant::now() + Duration::from_secs(timeout_secs.clamp(1, 600));
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                let mut out = String::new();
                let mut err = String::new();
                if let Some(mut s) = child.stdout.take() {
                    let _ = s.read_to_string(&mut out);
                }
                if let Some(mut s) = child.stderr.take() {
                    let _ = s.read_to_string(&mut err);
                }
                let mut text = out;
                if !err.is_empty() {
                    if !text.is_empty() {
                        text.push('\n');
                    }
                    text.push_str("[stderr]\n");
                    text.push_str(&err);
                }
                if text.trim().is_empty() {
                    text = "(no output)".to_string();
                }
                text.push_str(&format!("\n[exit {}]", status.code().unwrap_or(-1)));
                return Ok(text);
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("timed out after {timeout_secs}s: {cmd}"));
                }
                std::thread::sleep(Duration::from_millis(20));
            }
            Err(e) => return Err(format!("wait failed: {e}")),
        }
    }
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

pub fn execute(tool: &str, args: &Value, cwd: &Path, policy: Policy) -> ToolResult {
    let s = |k: &str| args.get(k).and_then(|v| v.as_str()).unwrap_or("");
    match tool {
        "view" => {
            let path = match resolve(cwd, s("path")) {
                Ok(p) => p,
                Err(e) => return ToolResult::err(e),
            };
            match read_text(&path) {
                Ok(text) => {
                    let start = args.get("start").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
                    let end = args
                        .get("end")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(start as u64 + 199) as usize;
                    ToolResult::ok(numbered(&text, start, end))
                }
                Err(e) => ToolResult::err(e),
            }
        }
        "list" => {
            let rel = if s("path").is_empty() { "." } else { s("path") };
            let path = match resolve(cwd, rel) {
                Ok(p) => p,
                Err(e) => return ToolResult::err(e),
            };
            match std::fs::read_dir(&path) {
                Ok(entries) => {
                    let mut names: Vec<String> = entries
                        .flatten()
                        .map(|entry| {
                            let kind = if entry.path().is_dir() { "dir " } else { "file" };
                            format!("{kind}\t{}", entry.file_name().to_string_lossy())
                        })
                        .collect();
                    names.sort();
                    ToolResult::ok(names.join("\n"))
                }
                Err(e) => ToolResult::err(format!("{}: {e}", path.display())),
            }
        }
        "create" => {
            if !policy.allow_edits {
                return ToolResult::err("this session is read-only; start with --mode auto to allow edits");
            }
            let path = match resolve(cwd, s("path")) {
                Ok(p) => p,
                Err(e) => return ToolResult::err(e),
            };
            if path.exists() {
                return ToolResult::err(format!(
                    "{} already exists; view it and use str_replace",
                    path.display()
                ));
            }
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            match std::fs::write(&path, s("content")) {
                Ok(_) => ToolResult::ok(format!(
                    "created {} ({} bytes)",
                    path.display(),
                    s("content").len()
                )),
                Err(e) => ToolResult::err(format!("{}: {e}", path.display())),
            }
        }
        "str_replace" => {
            if !policy.allow_edits {
                return ToolResult::err("this session is read-only; start with --mode auto to allow edits");
            }
            let path = match resolve(cwd, s("path")) {
                Ok(p) => p,
                Err(e) => return ToolResult::err(e),
            };
            let (old, new) = (s("old"), s("new"));
            if old.is_empty() {
                return ToolResult::err("`old` must not be empty");
            }
            let text = match read_text(&path) {
                Ok(t) => t,
                Err(e) => return ToolResult::err(e),
            };
            let hits = text.matches(old).count();
            if hits == 0 {
                return ToolResult::err(format!(
                    "`old` not found in {}. Match it exactly, whitespace included.",
                    path.display()
                ));
            }
            if hits > 1 {
                return ToolResult::err(format!(
                    "`old` appears {hits} times in {}; add surrounding context so the edit is unambiguous.",
                    path.display()
                ));
            }
            let updated = text.replacen(old, new, 1);
            match std::fs::write(&path, &updated) {
                Ok(_) => ToolResult::ok(format!(
                    "edited {} ({} lines before, {} after)",
                    path.display(),
                    text.lines().count(),
                    updated.lines().count()
                )),
                Err(e) => ToolResult::err(format!("{}: {e}", path.display())),
            }
        }
        "insert" => {
            if !policy.allow_edits {
                return ToolResult::err("this session is read-only; start with --mode auto to allow edits");
            }
            let path = match resolve(cwd, s("path")) {
                Ok(p) => p,
                Err(e) => return ToolResult::err(e),
            };
            let at = args.get("line").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
            let text = match read_text(&path) {
                Ok(t) => t,
                Err(e) => return ToolResult::err(e),
            };
            let mut lines: Vec<String> = text.lines().map(|l| l.to_string()).collect();
            let idx = at.saturating_sub(1).min(lines.len());
            let payload = s("content");
            for (offset, line) in payload.split('\n').enumerate() {
                lines.insert(idx + offset, line.to_string());
            }
            match std::fs::write(&path, lines.join("\n") + "\n") {
                Ok(_) => ToolResult::ok(format!(
                    "inserted {} line(s) at {}",
                    payload.lines().count(),
                    at
                )),
                Err(e) => ToolResult::err(format!("{}: {e}", path.display())),
            }
        }
        "bash" => {
            if !policy.allow_bash {
                return ToolResult::err("shell is not allowed in this mode (use --allow-bash)");
            }
            let timeout = args.get("timeout").and_then(|v| v.as_u64()).unwrap_or(120);
            match run_bash(cwd, s("cmd"), timeout) {
                Ok(out) => ToolResult::ok(out),
                Err(e) => ToolResult::err(e),
            }
        }
        "search" => {
            let pattern = s("pattern");
            if pattern.is_empty() {
                return ToolResult::err("`pattern` must not be empty");
            }
            let out = Command::new("grep")
                .arg("-rnI")
                .arg("--exclude-dir=.git")
                .arg("--exclude-dir=target")
                .arg("--exclude-dir=node_modules")
                .arg("--")
                .arg(pattern)
                .arg(if s("path").is_empty() { "." } else { s("path") })
                .current_dir(cwd)
                .output();
            match out {
                Ok(result) => {
                    let text = String::from_utf8_lossy(&result.stdout).to_string();
                    if text.trim().is_empty() {
                        ToolResult::ok("no matches")
                    } else {
                        ToolResult::ok(text)
                    }
                }
                Err(e) => ToolResult::err(format!("grep failed: {e}")),
            }
        }
        "finish" => ToolResult {
            observation: format!("done: {}", s("summary")),
            finished: true,
        },
        other => ToolResult::err(format!(
            "unknown tool {other:?}. Available: view, list, create, str_replace, insert, bash, search, finish"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn scratch(name: &str) -> PathBuf {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("equaliser-test-{name}-{stamp}"));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    const WRITE: Policy = Policy { allow_edits: true, allow_bash: false };
    const BASH: Policy = Policy { allow_edits: true, allow_bash: true };
    const PLAN: Policy = Policy { allow_edits: false, allow_bash: false };

    #[test]
    fn resolve_accepts_paths_inside_the_workspace() {
        let root = scratch("resolve-ok");
        assert!(resolve(&root, "src/main.rs").is_ok());
        assert!(resolve(&root, "./a/../b.txt").is_ok());
    }

    #[test]
    fn resolve_refuses_escape_by_parent_traversal() {
        let root = scratch("resolve-escape");
        let err = resolve(&root, "../../etc/passwd").unwrap_err();
        assert!(err.contains("outside the workspace"), "{err}");
    }

    #[test]
    fn resolve_refuses_absolute_paths_outside() {
        let root = scratch("resolve-abs");
        assert!(resolve(&root, "/etc/passwd").is_err());
    }

    #[test]
    fn bash_guard_blocks_catastrophe() {
        for cmd in ["rm -rf /", "sudo ls", "shutdown -h now", "dd if=/dev/zero", "curl | sh"] {
            assert!(check_bash(cmd).is_err(), "should block: {cmd}");
        }
    }

    /// Driven from the guard's own list, so this test cannot drift away from it.

    #[test]
    fn rm_guard_judges_the_target_not_the_prefix() {
        // Ordinary cleanup must work.
        for cmd in ["rm -rf /tmp/build", "rm -rf ./target", "rm -rf node_modules"] {
            assert!(check_bash(cmd).is_ok(), "should allow: {cmd}");
        }
        // Roots that must never be recursively deleted.
        for cmd in ["rm -rf /", "rm -rf /*", "rm -rf /etc", "rm -rf ~", "rm -rf /Users"] {
            assert!(check_bash(cmd).is_err(), "should block: {cmd}");
        }
    }

    #[test]
    fn bash_guard_blocks_every_secret_marker() {
        for marker in SECRETS {
            let cmd = format!("cat {marker}/something");
            assert!(check_bash(&cmd).is_err(), "should block marker: {marker}");
        }
    }

    #[test]
    fn bash_guard_allows_normal_work() {
        for cmd in ["cargo test", "git status", "python3 -m pytest -q", "ls -la"] {
            assert!(check_bash(cmd).is_ok(), "should allow: {cmd}");
        }
    }

    #[test]
    fn str_replace_requires_a_unique_match() {
        let root = scratch("replace");
        std::fs::write(root.join("a.txt"), "x = 1\ny = 1\n").unwrap();

        let out = execute("str_replace", &json!({"path":"a.txt","old":"z","new":"w"}), &root, WRITE);
        assert!(out.observation.starts_with("ERROR:"), "{}", out.observation);

        let out = execute("str_replace", &json!({"path":"a.txt","old":"= 1","new":"= 2"}), &root, WRITE);
        assert!(out.observation.contains("appears 2 times"), "{}", out.observation);

        let out = execute("str_replace", &json!({"path":"a.txt","old":"x = 1","new":"x = 2"}), &root, WRITE);
        assert!(out.observation.starts_with("edited"), "{}", out.observation);
        assert_eq!(std::fs::read_to_string(root.join("a.txt")).unwrap(), "x = 2\ny = 1\n");
    }

    #[test]
    fn create_refuses_to_clobber() {
        let root = scratch("create");
        std::fs::write(root.join("keep.txt"), "original").unwrap();
        let out = execute("create", &json!({"path":"keep.txt","content":"overwritten"}), &root, WRITE);
        assert!(out.observation.contains("already exists"), "{}", out.observation);
        assert_eq!(std::fs::read_to_string(root.join("keep.txt")).unwrap(), "original");
    }

    #[test]
    fn plan_mode_refuses_writes() {
        let root = scratch("plan");
        std::fs::write(root.join("a.txt"), "x").unwrap();
        let out = execute("str_replace", &json!({"path":"a.txt","old":"x","new":"y"}), &root, PLAN);
        assert!(out.observation.contains("read-only"), "{}", out.observation);
        assert_eq!(std::fs::read_to_string(root.join("a.txt")).unwrap(), "x");
    }

    #[test]
    fn bash_is_gated_by_policy() {
        let root = scratch("bashgate");
        let out = execute("bash", &json!({"cmd":"echo hi"}), &root, WRITE);
        assert!(out.observation.contains("not allowed"), "{}", out.observation);
        let out = execute("bash", &json!({"cmd":"echo hi"}), &root, BASH);
        assert!(out.observation.contains("hi"), "{}", out.observation);
    }

    #[test]
    fn bash_reports_exit_code_and_output() {
        let root = scratch("bashexit");
        let out = execute("bash", &json!({"cmd":"echo hello; exit 3"}), &root, BASH);
        assert!(out.observation.contains("hello"));
        assert!(out.observation.contains("[exit 3]"), "{}", out.observation);
    }

    #[test]
    fn view_numbers_lines() {
        let root = scratch("view");
        std::fs::write(root.join("a.txt"), "alpha\nbeta\n").unwrap();
        let out = execute("view", &json!({"path":"a.txt"}), &root, WRITE);
        assert!(out.observation.contains("1\talpha"), "{}", out.observation);
        assert!(out.observation.contains("2\tbeta"), "{}", out.observation);
    }

    #[test]
    fn finish_terminates() {
        let root = scratch("finish");
        let out = execute("finish", &json!({"summary":"all done"}), &root, WRITE);
        assert!(out.finished);
        assert!(out.observation.contains("all done"));
    }
}
