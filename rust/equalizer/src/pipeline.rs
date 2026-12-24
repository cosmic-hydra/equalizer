//! The run-verify-resume loop.
//!
//! The Agent API runs a turn and stops. It has no idea whether the work it
//! did compiles, passes tests, or is even in the right repo. Equalizer adds
//! exactly that: give it a command that decides pass/fail, and it re-enters
//! the same conversation with the failure text — first error first — until
//! the command is green or the attempt budget runs out.

use crate::agent::{self, Stopped, Turn};
use crate::prompt;
use crate::tools;
use serde::Serialize;
use serde_json::Value;
use std::path::Path;
use std::process::Stdio;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Serialize)]
pub struct Verification {
    pub command: String,
    pub passed: bool,
    pub exit_code: i32,
    pub output: String,
}

#[derive(Debug, Clone)]
pub struct Settings<'a> {
    pub prompt: &'a str,
    pub test: Option<&'a str>,
    /// Keep going after a red verification, up to this many runs in total.
    pub attempts: usize,
    /// The engine as a fallback chain: one entry is `model`, more are
    /// `models` tried in order by the API.
    pub models: Vec<String>,
    pub effort: Option<&'a str>,
    /// Bound on tool-calling rounds per attempt.
    pub max_steps: usize,
    /// Wall clock per attempt, e.g. "20m".
    pub timeout: Option<&'a str>,
    /// Dollar bound for the whole run, checked before every request.
    pub max_cost: Option<f64>,
    /// Replay budget: above this, old tool outputs are compacted.
    pub compact_chars: usize,
    /// Retries for 429/5xx, with backoff.
    pub retries: usize,
    /// Let the denylisted shell commands through.
    pub yolo: bool,
    /// Continue a previous run: its stamp, or a path to a conversation.json.
    pub resume: Option<&'a str>,
    pub skills: Vec<String>,
    pub max_verify_output: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Attempt {
    pub index: usize,
    pub stopped: String,
    pub ok: bool,
    pub answer: String,
    pub steps: usize,
    pub tool_calls: usize,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cost: f64,
    pub seconds: f64,
    pub verification: Option<Verification>,
    /// `git diff --stat` after the attempt, when the copy is a git repo:
    /// what the run changed, reviewable without re-reading the transcript.
    pub diff: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub run: String,
    pub prompt: String,
    pub test: Option<String>,
    pub attempts_used: usize,
    pub verified: bool,
    /// True only when a verification command ran and passed. A run with no
    /// `--test` reports `verified: false` — the harness did not check the
    /// work, and it should not pretend otherwise.
    pub success: bool,
    /// Where the conversation lives, so a human or a follow-up can resume it.
    pub conversation: Option<String>,
    pub total_cost: f64,
    pub total_input_tokens: u64,
    pub total_output_tokens: u64,
    pub attempts: Vec<Attempt>,
    pub stopped: String,
    pub remedy: String,
}

pub struct Outcome {
    pub report: Report,
    pub events: Vec<Value>,
    pub workdir: std::path::PathBuf,
}

/// Run one verification command to completion, capturing combined output.
pub fn verify(command: &str, cwd: &Path, limit: usize) -> Verification {
    let output = std::process::Command::new("sh")
        .arg("-c")
        .arg(command)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .output();

    match output {
        Ok(out) => {
            let mut text = String::from_utf8_lossy(&out.stdout).to_string();
            text.push_str(&String::from_utf8_lossy(&out.stderr));
            Verification {
                command: command.to_string(),
                passed: out.status.success(),
                exit_code: out.status.code().unwrap_or(-1),
                output: tail_chars(&text, limit),
            }
        }
        Err(e) => Verification {
            command: command.to_string(),
            passed: false,
            exit_code: -1,
            output: format!("could not run verification: {e}"),
        },
    }
}

/// Keep the end of a long log: build tools put the error there.
pub fn tail_chars(text: &str, limit: usize) -> String {
    let trimmed = text.trim_end();
    if trimmed.chars().count() <= limit {
        return trimmed.to_string();
    }
    let cut: String = trimmed
        .chars()
        .rev()
        .take(limit)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    format!("…(truncated)\n{cut}")
}

/// Parse a duration like "90s", "20m", or "1h30m".
pub fn parse_duration(text: &str) -> Result<Duration, String> {
    let mut total = 0u64;
    let mut number = String::new();
    let mut saw_unit = false;
    for ch in text.chars() {
        if ch.is_ascii_digit() {
            number.push(ch);
            continue;
        }
        let value: u64 = number
            .parse()
            .map_err(|_| format!("cannot read a duration in `{text}`"))?;
        number.clear();
        let seconds = match ch {
            's' => value,
            'm' => value * 60,
            'h' => value * 3600,
            other => return Err(format!("unknown unit `{other}` in `{text}`")),
        };
        total = total.saturating_add(seconds);
        saw_unit = true;
    }
    if !number.is_empty() {
        // A bare number counts as seconds.
        let value: u64 = number
            .parse()
            .map_err(|_| format!("cannot read a duration in `{text}`"))?;
        total = total.saturating_add(value);
        saw_unit = true;
    }
    if !saw_unit {
        return Err(format!("cannot read a duration in `{text}`"));
    }
    Ok(Duration::from_secs(total))
}

fn feedback(v: &Verification) -> String {
    // Lead with the cause: the model's job starts at the first error, and the
    // rest of the log is mostly fallout.
    let first = crate::pack::first_error_line(&v.output)
        .map(|l| format!("First error: {}\n\n", l.trim()))
        .unwrap_or_default();
    format!(
        "The verification command failed (exit {}).\n\n\
         Command: {}\n\n\
         {first}\
         Output:\n{}\n\n\
         Fix the cause so this command passes. Re-run the command yourself. \
         Do not change the command, a test, or CI configuration.",
        v.exit_code, v.command, v.output
    )
}

/// Where a run's scratch lives: `.equalizer/runs/<stamp>/`.
pub fn run_dir(root: &Path, stamp: &str) -> std::path::PathBuf {
    let dir = root
        .join(".equalizer")
        .join("runs")
        .join(stamp);
    let _ = std::fs::create_dir_all(&dir);
    dir
}

/// Load a conversation to resume: a path, or a previous run's stamp.
pub fn load_conversation(workdir: &Path, resume: &str) -> Result<Vec<Value>, String> {
    let direct = Path::new(resume);
    let path = if direct.is_file() {
        direct.to_path_buf()
    } else {
        let candidate = run_dir(workdir, resume).join("conversation.json");
        if !candidate.is_file() {
            return Err(format!(
                "cannot resume: no conversation at {} (pass a previous run's \
stamp, or a path to its conversation.json)",
                candidate.display()
            ));
        }
        candidate
    };
    let text = std::fs::read_to_string(&path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| {
        format!(
            "cannot resume: {} is not a conversation this version wrote ({e})",
            path.display()
        )
    })
}

fn save_conversation(dir: &Path, conversation: &[Value]) -> Option<String> {
    let path = dir.join("conversation.json");
    let text = serde_json::to_string_pretty(conversation).ok()?;
    std::fs::write(&path, text).ok()?;
    Some(path.display().to_string())
}

/// What a git checkout changed: the stat line plus the untracked files, so a
/// run's effect is reviewable without re-reading the transcript. `None` for
/// copies that are not git repos.
pub fn git_diff(workdir: &Path) -> Option<String> {
    if !workdir.join(".git").exists() {
        return None;
    }
    let stat = std::process::Command::new("git")
        .args(["diff", "--stat"])
        .current_dir(workdir)
        .output()
        .ok()?;
    let untracked = std::process::Command::new("git")
        .args(["status", "--short"])
        .current_dir(workdir)
        .output()
        .ok()?;
    let mut text = String::new();
    text.push_str(&String::from_utf8_lossy(&stat.stdout).trim_end());
    text.push('\n');
    text.push_str(&String::from_utf8_lossy(&untracked.stdout).trim_end());
    let text = text.trim();
    if text.is_empty() {
        Some("(no changes)".to_string())
    } else {
        Some(text.to_string())
    }
}

pub fn run(settings: &Settings, workdir: &Path, stamp: &str) -> Result<Outcome, String> {
    let dir = run_dir(workdir, stamp);
    tools::set_workdir(workdir.to_path_buf());
    tools::allow_dangerous(settings.yolo);
    let schemas = tools::schemas();
    let instructions = prompt::instructions(workdir, &settings.skills);
    let models: Vec<String> = if settings.models.is_empty() {
        vec![agent::DEFAULT_MODEL.to_string()]
    } else {
        settings.models.clone()
    };

    let mut conversation = match settings.resume {
        Some(resume) => load_conversation(workdir, resume)?,
        None => Vec::new(),
    };

    let timeout = settings
        .timeout
        .map(parse_duration)
        .transpose()?;

    let mut attempts: Vec<Attempt> = Vec::new();
    let mut events: Vec<Value> = Vec::new();
    let mut message = settings.prompt.to_string();
    let mut total_cost = 0.0;
    let mut total_input = 0u64;
    let mut total_output = 0u64;
    let mut saved_conversation: Option<String> = None;

    for index in 1..=settings.attempts.max(1) {
        let deadline = timeout.map(|d| Instant::now() + d);
        // The cost bound covers the whole run, so an attempt gets whatever
        // is left of it.
        let remaining_cost = settings.max_cost.map(|max| (max - total_cost).max(0.0));
        let turn = Turn {
            models: &models,
            effort: settings.effort,
            instructions: &instructions,
            conversation: conversation.clone(),
            message: &message,
            tools: &schemas,
            max_steps: settings.max_steps,
            deadline,
            max_cost: remaining_cost,
            compact_chars: settings.compact_chars,
            retries: settings.retries,
            cache_key: stamp,
        };
        let result = agent::run_turn(&turn);
        events.extend(result.events.iter().cloned());
        conversation = result.conversation.clone();
        saved_conversation = save_conversation(&dir, &conversation);
        total_cost += result.cost;
        total_input += result.input_tokens;
        total_output += result.output_tokens;

        let diff = git_diff(workdir);
        let attempt = Attempt {
            index,
            stopped: result.stopped.name(),
            ok: result.stopped.ok(),
            answer: result.answer.clone(),
            steps: result.steps,
            tool_calls: result.tool_calls,
            input_tokens: result.input_tokens,
            output_tokens: result.output_tokens,
            cost: result.cost,
            seconds: result.duration.as_secs_f64(),
            verification: None,
            diff,
        };

        if !result.stopped.ok() {
            attempts.push(attempt);
            let stopped = result.stopped.clone();
            return Ok(finish(
                settings, stamp, attempts, events, workdir, saved_conversation,
                total_cost, total_input, total_output, stopped.name(), stopped.remedy().to_string(),
            ));
        }

        let Some(command) = settings.test else {
            attempts.push(attempt);
            return Ok(finish(
                settings, stamp, attempts, events, workdir, saved_conversation,
                total_cost, total_input, total_output,
                "Finished".into(), "no --test given, so nothing was verified".into(),
            ));
        };

        let check = verify(command, workdir, settings.max_verify_output);
        let passed = check.passed;
        let mut attempt = attempt;
        attempt.verification = Some(check.clone());
        attempts.push(attempt);

        if passed {
            return Ok(finish(
                settings, stamp, attempts, events, workdir, saved_conversation,
                total_cost, total_input, total_output,
                "Finished".into(), "nothing to do".into(),
            ));
        }
        if index < settings.attempts {
            // The run's cost bound rules the whole run: an attempt that
            // spent it ends the run, not just the attempt.
            if let Some(max) = settings.max_cost {
                if total_cost >= max {
                    return Ok(finish(
                        settings, stamp, attempts, events, workdir, saved_conversation,
                        total_cost, total_input, total_output,
                        "CostBudget".into(), Stopped::CostBudget.remedy().to_string(),
                    ));
                }
            }
            message = feedback(&check);
        }
    }

    Ok(finish(
        settings, stamp, attempts, events, workdir, saved_conversation,
        total_cost, total_input, total_output,
        "Finished".into(),
        "verification still failing after every attempt; read the outputs".into(),
    ))
}

#[allow(clippy::too_many_arguments)]
fn finish(
    settings: &Settings,
    stamp: &str,
    attempts: Vec<Attempt>,
    events: Vec<Value>,
    workdir: &Path,
    conversation: Option<String>,
    total_cost: f64,
    total_input: u64,
    total_output: u64,
    stopped: String,
    remedy: String,
) -> Outcome {
    let verified = attempts
        .last()
        .and_then(|a| a.verification.as_ref())
        .map(|v| v.passed)
        .unwrap_or(false);
    let success = attempts.last().map(|a| a.ok).unwrap_or(false) && (verified || settings.test.is_none());
    let _ = workdir;
    Outcome {
        report: Report {
            run: stamp.to_string(),
            prompt: settings.prompt.to_string(),
            test: settings.test.map(str::to_string),
            attempts_used: attempts.len(),
            verified,
            success,
            conversation,
            total_cost,
            total_input_tokens: total_input,
            total_output_tokens: total_output,
            attempts,
            stopped,
            remedy,
        },
        events,
        workdir: run_dir(workdir, stamp),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_keeps_the_end_of_long_output() {
        let long = "a".repeat(500) + "THE ERROR";
        let cut = tail_chars(&long, 50);
        assert!(cut.contains("THE ERROR"));
        assert!(cut.contains("truncated"));
        assert!(cut.chars().count() < 100);
    }

    #[test]
    fn tail_leaves_short_output_alone() {
        assert_eq!(tail_chars("  build ok  \n\n", 200), "  build ok");
        assert_eq!(tail_chars("ok", 200), "ok");
    }

    #[test]
    fn durations_parse_in_every_documented_shape() {
        assert_eq!(parse_duration("90s"), Ok(Duration::from_secs(90)));
        assert_eq!(parse_duration("20m"), Ok(Duration::from_secs(1200)));
        assert_eq!(parse_duration("1h30m"), Ok(Duration::from_secs(5400)));
        assert_eq!(parse_duration("45"), Ok(Duration::from_secs(45)));
        assert!(parse_duration("").is_err());
        assert!(parse_duration("1x").is_err());
        assert!(parse_duration("m").is_err());
    }

    #[test]
    fn feedback_names_command_and_exit_code() {
        let v = Verification {
            command: "cargo test".into(),
            passed: false,
            exit_code: 101,
            output: "assertion failed".into(),
        };
        let text = feedback(&v);
        assert!(text.contains("cargo test"));
        assert!(text.contains("101"));
        assert!(text.contains("assertion failed"));
        assert!(text.contains("First error: assertion failed"), "{text}");
        assert!(text.contains("Re-run the command"), "{text}");
    }

    #[test]
    fn verify_reports_pass_and_fail() {
        let cwd = std::path::Path::new("/tmp");
        assert!(verify("true", cwd, 100).passed);
        let red = verify("exit 3", cwd, 100);
        assert!(!red.passed);
        assert_eq!(red.exit_code, 3);
    }

    #[test]
    fn verify_captures_stderr_too() {
        let cwd = std::path::Path::new("/tmp");
        let v = verify("echo boom >&2; exit 1", cwd, 100);
        assert!(v.output.contains("boom"), "{}", v.output);
    }
}
