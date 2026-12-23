//! The run-verify-resume loop.
//!
//! `perplexity computer exec` runs a task and stops. It has no idea whether the
//! work it did compiles, passes tests, or is even in the right repo. Equalizer
//! adds exactly that: give it a command that decides pass/fail, and it will
//! re-enter the same session with the failure text until the command is green
//! or the attempt budget runs out.

use crate::pack;
use crate::perplexity::{self, ExecRequest, ExecResult};
use serde::Serialize;
use std::path::Path;
use std::process::Stdio;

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
    pub model: Option<&'a str>,
    pub effort: Option<&'a str>,
    pub timeout: Option<&'a str>,
    /// Resume an existing session instead of starting a new one.
    pub resume: Option<&'a str>,
    pub interactive: bool,
    pub max_verify_output: usize,
    /// Skill loaded on the session's first message, if any.
    pub skill: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct Attempt {
    pub index: usize,
    pub stopped: String,
    pub ok: bool,
    pub answer: String,
    pub session_url: Option<String>,
    pub credits: Option<f64>,
    pub seconds: f64,
    pub verification: Option<Verification>,
    pub event_count: usize,
    pub command: String,
    /// Machine-readable reason from the CLI's `error` event, when present.
    pub code: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub prompt: String,
    pub test: Option<String>,
    pub attempts_used: usize,
    pub verified: bool,
    /// True only when a verification command ran and passed. A run with no
    /// `--test` reports `verified: false` — the harness did not check the work,
    /// and it should not pretend otherwise.
    pub success: bool,
    pub session_url: Option<String>,
    pub total_credits: f64,
    pub attempts: Vec<Attempt>,
    pub stopped: String,
    pub remedy: String,
}

pub struct Outcome {
    pub report: Report,
    pub events: Vec<serde_json::Value>,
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
                output: tail(&text, limit),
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
fn tail(text: &str, limit: usize) -> String {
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

fn feedback(v: &Verification) -> String {
    // Lead with the cause: the model's job starts at the first error, and the
    // rest of the log is mostly fallout.
    let first = pack::first_error_line(&v.output)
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

pub fn run(settings: &Settings, workdir: &Path, stamp: &str) -> Result<Outcome, String> {
    let mut attempts: Vec<Attempt> = Vec::new();
    let mut events: Vec<serde_json::Value> = Vec::new();
    let mut session_url: Option<String> = None;
    let mut resume: Option<String> = settings.resume.map(str::to_string);
    let mut prompt = settings.prompt.to_string();
    let mut total_credits = 0.0;

    for index in 1..=settings.attempts.max(1) {
        let dir = perplexity::scratch_dir(workdir, &format!("{stamp}-{index}"));
        let answer_path = dir.join("answer.txt");
        let events_path = dir.join("events.ndjson");

        let req = ExecRequest {
            prompt: &prompt,
            resume: resume.as_deref(),
            model: settings.model,
            effort: settings.effort,
            timeout: settings.timeout,
            cwd: workdir,
            events_path: &events_path,
            answer_path: &answer_path,
            interactive: settings.interactive,
            // The skill teaches the task loop; it belongs to the session's
            // first message. A resumed session already carries it.
            skill: if index == 1 {
                settings.skill.as_deref()
            } else {
                None
            },
        };

        let result: ExecResult = perplexity::exec(&req)?;
        events.extend(result.events.iter().cloned());
        total_credits += result.credits.unwrap_or(0.0);
        if session_url.is_none() {
            session_url = result.session_url.clone();
        }
        resume = result.session_url.clone().or(resume);

        let mut attempt = Attempt {
            index,
            stopped: format!("{:?}", result.stopped),
            ok: result.stopped.ok(),
            answer: result.answer.clone(),
            session_url: result.session_url.clone(),
            credits: result.credits,
            seconds: result.duration.as_secs_f64(),
            verification: None,
            event_count: result.events.len(),
            command: result.command.clone(),
            code: result.error_code.clone(),
        };

        if !result.stopped.ok() {
            // A non-zero status means the turn did not complete. Retrying with
            // more prose would be guessing; report the remedy instead.
            attempts.push(attempt);
            return Ok(Outcome {
                report: Report {
                    prompt: settings.prompt.to_string(),
                    test: settings.test.map(str::to_string),
                    attempts_used: index,
                    verified: false,
                    success: false,
                    session_url,
                    total_credits,
                    attempts,
                    stopped: format!("{:?}", result.stopped),
                    remedy: result.stopped.remedy().to_string(),
                },
                events,
                workdir: dir,
            });
        }

        let Some(command) = settings.test else {
            // Nothing to check against: the CLI finished, but "finished" is not
            // "correct". Say so rather than claiming a pass.
            attempts.push(attempt);
            return Ok(Outcome {
                report: Report {
                    prompt: settings.prompt.to_string(),
                    test: None,
                    attempts_used: index,
                    verified: false,
                    success: true,
                    session_url,
                    total_credits,
                    attempts,
                    stopped: "Finished".into(),
                    remedy: "no --test given, so nothing was verified".into(),
                },
                events,
                workdir: dir,
            });
        };

        let check = verify(command, workdir, settings.max_verify_output);
        let passed = check.passed;
        if !passed && index < settings.attempts {
            prompt = feedback(&check);
        }
        attempt.verification = Some(check);

        let all_green = passed;
        attempts.push(attempt);

        if all_green {
            return Ok(Outcome {
                report: Report {
                    prompt: settings.prompt.to_string(),
                    test: Some(command.to_string()),
                    attempts_used: index,
                    verified: true,
                    success: true,
                    session_url,
                    total_credits,
                    attempts,
                    stopped: "Finished".into(),
                    remedy: "nothing to do".into(),
                },
                events,
                workdir: dir,
            });
        }
    }

    Ok(Outcome {
        report: Report {
            prompt: settings.prompt.to_string(),
            test: settings.test.map(str::to_string),
            attempts_used: settings.attempts.max(1),
            verified: false,
            success: false,
            session_url,
            total_credits,
            attempts,
            stopped: "Finished".into(),
            remedy: "verification still failing after every attempt; read the outputs".into(),
        },
        events,
        workdir: workdir.to_path_buf(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tail_keeps_the_end_of_long_output() {
        let long = "a".repeat(500) + "THE ERROR";
        let cut = tail(&long, 50);
        assert!(cut.contains("THE ERROR"));
        assert!(cut.contains("truncated"));
        assert!(cut.chars().count() < 100);
    }

    #[test]
    fn tail_leaves_short_output_alone() {
        // Only trailing blank space is dropped; leading indentation is part of
        // the log and stays.
        assert_eq!(tail("  build ok  \n\n", 200), "  build ok");
        assert_eq!(tail("ok", 200), "ok");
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
