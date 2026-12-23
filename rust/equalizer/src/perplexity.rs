//! Driver for the Perplexity CLI.
//!
//! Equalizer does not talk to a model. It runs `perplexity computer exec`, the
//! documented headless entry point, and reads what that gives a script:
//!
//! - NDJSON on stdout with `--json` (`session.started`, `turn.usage`, `error`, …)
//! - the final answer via `--output-last-message FILE`
//! - an exit status that encodes *why* a run stopped, not just that it did
//!
//! The answer is taken from the file rather than guessed out of the event
//! stream, because the message event shape is not part of the documented
//! contract and this driver should not break when it changes.

use serde_json::Value;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// Why a run stopped, mapped from the CLI's documented exit statuses.
#[derive(Debug, Clone, PartialEq)]
pub enum Stopped {
    Finished,
    SignedOut,
    NeedsInput,
    NotEnabled,
    Unavailable,
    UpdateRequired,
    OutOfCredits,
    TimedOut,
    Interrupted,
    Failed(i32),
}

impl Stopped {
    pub fn from_code(code: i32) -> Stopped {
        match code {
            0 => Stopped::Finished,
            3 | 4 => Stopped::SignedOut,
            5 => Stopped::NeedsInput,
            6 => Stopped::NotEnabled,
            7 => Stopped::Unavailable,
            8 => Stopped::UpdateRequired,
            9 => Stopped::OutOfCredits,
            124 => Stopped::TimedOut,
            130 => Stopped::Interrupted,
            other => Stopped::Failed(other),
        }
    }

    /// What the operator should do about it. The CLI gives the number; the
    /// harness gives the next step.
    pub fn remedy(&self) -> &'static str {
        match self {
            Stopped::Finished => "nothing to do",
            Stopped::SignedOut => "run `perplexity login --device-auth`",
            Stopped::NeedsInput => "the session asked for approval or an answer; open the session link",
            Stopped::NotEnabled => {
                "this account has no Computer access: `perplexity computer status` shows the plan, \
                 and Computer needs a paid one"
            }
            Stopped::Unavailable => "temporarily unavailable; retry later",
            Stopped::UpdateRequired => "run `perplexity update`",
            Stopped::OutOfCredits => "out of credits or over a spending limit; check billing",
            Stopped::TimedOut => "raise --timeout, or split the task",
            Stopped::Interrupted => "interrupted before the turn finished",
            Stopped::Failed(_) => "read the events file; the CLI reported an unexpected status",
        }
    }

    /// The `error` event carries a `code` string as well as the exit status.
    /// Mapping it too means a stop is still named correctly if the status is
    /// ever 0 alongside an error event.
    pub fn from_event_code(code: &str) -> Option<Stopped> {
        match code {
            "not_enabled" => Some(Stopped::NotEnabled),
            "out_of_credits" | "credits" => Some(Stopped::OutOfCredits),
            "unauthenticated" | "signed_out" => Some(Stopped::SignedOut),
            "interaction_required" => Some(Stopped::NeedsInput),
            "unavailable" => Some(Stopped::Unavailable),
            "update_required" => Some(Stopped::UpdateRequired),
            "timeout" => Some(Stopped::TimedOut),
            _ => None,
        }
    }

    pub fn ok(&self) -> bool {
        matches!(self, Stopped::Finished)
    }
}

pub struct ExecRequest<'a> {
    pub prompt: &'a str,
    pub resume: Option<&'a str>,
    pub model: Option<&'a str>,
    pub effort: Option<&'a str>,
    pub timeout: Option<&'a str>,
    pub cwd: &'a Path,
    pub events_path: &'a Path,
    pub answer_path: &'a Path,
    pub interactive: bool,
    /// Skill to load for this run. Only meaningful on a session's first
    /// message; the CLI keeps loaded skill content for follow-ups.
    pub skill: Option<&'a str>,
}

pub struct ExecResult {
    pub stopped: Stopped,
    pub answer: String,
    pub events: Vec<Value>,
    pub session_url: Option<String>,
    pub credits: Option<f64>,
    /// Machine-readable reason from an `error` event, when one was emitted.
    pub error_code: Option<String>,
    pub duration: Duration,
    pub command: String,
}

/// Build the argv for one run. Kept separate so tests can assert on it.
pub fn build_args(req: &ExecRequest) -> Vec<String> {
    let mut args: Vec<String> = vec!["computer".into(), "exec".into()];
    args.push("--json".into());
    args.push("--usage".into());
    // Scripts cannot answer a prompt, so approvals are declined rather than
    // hanging the run until the timeout.
    args.push("--on-interaction".into());
    args.push(if req.interactive { "fail".into() } else { "deny".into() });
    args.push("--no-project".into());
    args.push("--output-last-message".into());
    args.push(req.answer_path.display().to_string());
    args.push("--events-file".into());
    args.push(req.events_path.display().to_string());
    if let Some(t) = req.timeout {
        args.push("--timeout".into());
        args.push(t.into());
    }
    if let Some(m) = req.model {
        args.push("--model".into());
        args.push(m.into());
    }
    if let Some(e) = req.effort {
        args.push("--effort".into());
        args.push(e.into());
    }
    if let Some(s) = req.resume {
        args.push("--resume".into());
        args.push(s.into());
    }
    if let Some(skill) = req.skill {
        args.push("--skill".into());
        args.push(skill.into());
    }
    args.push(req.prompt.into());
    args
}

pub fn exec(req: &ExecRequest) -> Result<ExecResult, String> {
    let args = build_args(req);
    let command = format!("perplexity {}", shell_join(&args));
    let started = Instant::now();
    let mut child = Command::new("perplexity")
        .args(&args)
        .current_dir(req.cwd)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot run `perplexity`: {e}. Is the CLI on PATH?"))?;

    let stdout = child.stdout.take().ok_or("no stdout pipe")?;
    let mut events: Vec<Value> = Vec::new();
    let mut session_url = None;
    let mut credits = None;
    let mut error_message: Option<String> = None;
    let mut error_code: Option<String> = None;
    let mut stderr_text = String::new();

    let reader = BufReader::new(stdout);
    for line in reader.lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
            match value.get("type").and_then(|v| v.as_str()).unwrap_or("") {
                "session.started" => {
                    session_url = value
                        .get("web_url")
                        .and_then(|v| v.as_str())
                        .map(str::to_string);
                }
                "turn.usage" => {
                    credits = value
                        .get("credits")
                        .and_then(|v| v.as_f64())
                        .or_else(|| value.get("used").and_then(|v| v.as_f64()));
                }
                "error" => {
                    if error_message.is_none() {
                        error_message = value
                            .get("error")
                            .or_else(|| value.get("message"))
                            .and_then(|v| v.as_str())
                            .map(str::to_string);
                    }
                    if error_code.is_none() {
                        error_code = value
                            .get("code")
                            .and_then(|v| v.as_str())
                            .map(str::to_string);
                    }
                }
                _ => {}
            }
            events.push(value);
        }
    }
    if let Some(mut err) = child.stderr.take() {
        use std::io::Read;
        let _ = err.read_to_string(&mut stderr_text);
    }
    let status = child.wait().map_err(|e| format!("wait failed: {e}"))?;
    let code = status.code().unwrap_or(-1);
    let mut stopped = Stopped::from_code(code);
    if stopped.ok() {
        // An error event alongside a zero status still means the turn did not
        // do the work; trust the event over the status.
        if let Some(mapped) = error_code.as_deref().and_then(Stopped::from_event_code) {
            stopped = mapped;
        }
    }

    let answer = std::fs::read_to_string(req.answer_path).unwrap_or_default();
    let mut result = ExecResult {
        stopped,
        answer,
        events,
        session_url,
        credits,
        error_code,
        duration: started.elapsed(),
        command,
    };
    if !result.stopped.ok() && result.answer.trim().is_empty() {
        // Surface the CLI's own words rather than only a number: prefer the
        // error event, fall back to stderr.
        result.answer = error_message
            .or_else(|| {
                stderr_text
                    .lines()
                    .rev()
                    .find(|l| !l.trim().is_empty())
                    .map(|l| l.trim().to_string())
            })
            .unwrap_or_default();
    }
    Ok(result)
}

fn shell_join(args: &[String]) -> String {
    args.iter()
        .map(|a| {
            if a.contains(' ') || a.contains('"') {
                format!("'{}'", a.replace('\'', "'\\''"))
            } else {
                a.clone()
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// Where per-run scratch files live.
pub fn scratch_dir(root: &Path, stamp: &str) -> PathBuf {
    let dir = root.join(".equalizer").join("runs").join(stamp);
    let _ = std::fs::create_dir_all(&dir);
    dir
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn request<'a>(answer: &'a Path, events: &'a Path, cwd: &'a Path) -> ExecRequest<'a> {
        ExecRequest {
            prompt: "fix the test",
            resume: None,
            model: Some("pplx_asi_deepseek_v4_1_flash_1214"),
            effort: Some("high"),
            timeout: Some("20m"),
            cwd,
            events_path: events,
            answer_path: answer,
            interactive: false,
            skill: None,
        }
    }

    #[test]
    fn args_are_script_safe_by_default() {
        let cwd = PathBuf::from("/tmp");
        let a = request(Path::new("/tmp/a"), Path::new("/tmp/e"), &cwd);
        let args = build_args(&a);
        assert!(args.contains(&"--on-interaction".to_string()));
        assert!(args.contains(&"deny".to_string()), "scripts must not wait for approvals");
        assert!(args.contains(&"--no-project".to_string()));
        assert!(args.contains(&"--json".to_string()));
        assert_eq!(args.last().unwrap(), "fix the test");
    }

    #[test]
    fn skill_is_passed_through() {
        let cwd = PathBuf::from("/tmp");
        let mut a = request(Path::new("/tmp/a"), Path::new("/tmp/e"), &cwd);
        a.skill = Some("equalizer-swe");
        let args = build_args(&a);
        let idx = args.iter().position(|x| x == "--skill").unwrap();
        assert_eq!(args[idx + 1], "equalizer-swe");
        let mut b = request(Path::new("/tmp/a"), Path::new("/tmp/e"), &cwd);
        b.skill = None;
        assert!(!build_args(&b).contains(&"--skill".to_string()));
    }

    #[test]
    fn interactive_mode_stops_on_questions() {
        let cwd = PathBuf::from("/tmp");
        let mut a = request(Path::new("/tmp/a"), Path::new("/tmp/e"), &cwd);
        a.interactive = true;
        assert!(build_args(&a).contains(&"fail".to_string()));
    }

    #[test]
    fn resume_is_passed_through() {
        let cwd = PathBuf::from("/tmp");
        let mut a = request(Path::new("/tmp/a"), Path::new("/tmp/e"), &cwd);
        a.resume = Some("https://www.perplexity.ai/computer/tasks/abc");
        let args = build_args(&a);
        let idx = args.iter().position(|x| x == "--resume").unwrap();
        assert_eq!(args[idx + 1], "https://www.perplexity.ai/computer/tasks/abc");
    }

    #[test]
    fn documented_exit_codes_map_to_remedies() {
        assert!(Stopped::from_code(0).ok());
        assert_eq!(Stopped::from_code(6), Stopped::NotEnabled);
        assert_eq!(Stopped::from_code(9), Stopped::OutOfCredits);
        assert_eq!(Stopped::from_code(5), Stopped::NeedsInput);
        assert_eq!(Stopped::from_code(124), Stopped::TimedOut);
        assert_eq!(Stopped::from_code(3), Stopped::SignedOut);
        assert_eq!(Stopped::from_code(42), Stopped::Failed(42));
        for code in [3, 5, 6, 7, 8, 9, 124] {
            let remedy = Stopped::from_code(code).remedy();
            assert!(!remedy.is_empty(), "code {code} needs a remedy");
        }
    }

    #[test]
    fn error_event_codes_are_mapped_too() {
        // The CLI emits {"type":"error","error":"…","code":"not_enabled"}.
        assert_eq!(Stopped::from_event_code("not_enabled"), Some(Stopped::NotEnabled));
        assert_eq!(Stopped::from_event_code("out_of_credits"), Some(Stopped::OutOfCredits));
        assert_eq!(Stopped::from_event_code("something_new"), None);
    }

    #[test]
    fn not_enabled_points_at_the_plan() {
        let remedy = Stopped::NotEnabled.remedy();
        assert!(remedy.contains("paid"), "{remedy}");
    }
}
