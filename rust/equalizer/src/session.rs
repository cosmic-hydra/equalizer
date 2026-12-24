//! Append-only run records.
//!
//! Every attempt leaves a line on disk under `.equalizer/run.jsonl` in the
//! working copy. A long job that spans hours should be auditable afterwards:
//! which prompt, what the verification said, what it cost in tokens and
//! dollars.

use crate::pipeline::Report;
use serde_json::json;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};

pub struct Recorder {
    path: Option<PathBuf>,
    stamp: String,
}

impl Recorder {
    pub fn open(workdir: &Path, stamp: &str) -> Recorder {
        let dir = workdir.join(".equalizer");
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("run.jsonl");
        Recorder {
            path: Some(path),
            stamp: stamp.to_string(),
        }
    }

    fn write(&mut self, line: serde_json::Value) {
        let Some(path) = &self.path else { return };
        let Ok(mut file) = OpenOptions::new().create(true).append(true).open(path) else {
            return;
        };
        let _ = writeln!(file, "{line}");
    }

    pub fn events(&mut self, events: &[serde_json::Value]) {
        if events.is_empty() {
            return;
        }
        self.write(json!({
            "kind": "events",
            "run": self.stamp,
            "count": events.len(),
        }));
    }

    pub fn report(&mut self, report: &Report) {
        let attempts: Vec<serde_json::Value> = report
            .attempts
            .iter()
            .map(|a| {
                json!({
                    "index": a.index,
                    "stopped": a.stopped,
                    "ok": a.ok,
                    "seconds": a.seconds,
                    "steps": a.steps,
                    "tool_calls": a.tool_calls,
                    "input_tokens": a.input_tokens,
                    "output_tokens": a.output_tokens,
                    "cost": a.cost,
                    "verified": a.verification.as_ref().map(|v| v.passed),
                    "answer_chars": a.answer.chars().count(),
                    "diff": a.diff,
                })
            })
            .collect();
        self.write(json!({
            "kind": "report",
            "run": self.stamp,
            "prompt": report.prompt,
            "test": report.test,
            "attempts_used": report.attempts_used,
            "verified": report.verified,
            "success": report.success,
            "stopped": report.stopped,
            "conversation": report.conversation,
            "total_cost": report.total_cost,
            "total_input_tokens": report.total_input_tokens,
            "total_output_tokens": report.total_output_tokens,
            "attempts": attempts,
        }));
    }
}
