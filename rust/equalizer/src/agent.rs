//! The loop.
//!
//! One model call, one tool call, one observation, repeat. The shape is ReAct
//! (Yao et al. 2023) restricted to a guarded action space (SWE-agent, Yang et
//! al. 2024), with failed attempts kept as explicit lessons (Reflexion, Shinn
//! et al. 2023) instead of being silently buried in a growing transcript.

use crate::model::{Message, Model};
use crate::prompt::system_prompt;
use crate::session::Session;
use crate::tools::{self, Policy};
use serde_json::{json, Value};
use std::path::Path;

pub struct Agent<'a> {
    pub model: &'a mut dyn Model,
    pub cwd: &'a Path,
    pub mode: String,
    pub policy: Policy,
    pub max_steps: usize,
    pub session: Option<&'a Session>,
    pub verbose: bool,
}

pub struct Outcome {
    pub finished: bool,
    pub summary: String,
    pub steps: usize,
    pub calls_blocked: usize,
}

/// Pull the last fenced ```json block, or the whole reply if it is one object.
fn parse_action(reply: &str) -> Option<(String, Value, String)> {
    let mut candidates: Vec<&str> = Vec::new();
    let mut rest = reply;
    while let Some(start) = rest.find("```json") {
        let after = &rest[start + 7..];
        if let Some(end) = after.find("```") {
            candidates.push(&after[..end]);
            rest = &after[end + 3..];
        } else {
            break;
        }
    }
    candidates.push(reply);
    for candidate in candidates.iter().rev() {
        let trimmed = candidate.trim().trim_start_matches('`').trim_end_matches('`').trim();
        if let Ok(value) = serde_json::from_str::<Value>(trimmed) {
            if let Some(tool) = value.get("tool").and_then(|v| v.as_str()) {
                let args = value.get("args").cloned().unwrap_or(json!({}));
                let thought = value
                    .get("thought")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                return Some((tool.to_string(), args, thought));
            }
        }
    }
    None
}

fn approx_chars(messages: &[Message]) -> usize {
    messages.iter().map(|m| m.content.len()).sum()
}

impl<'a> Agent<'a> {
    pub fn run(&mut self, task: &str) -> Result<Outcome, String> {
        let mut notes: Vec<String> = Vec::new();
        let mut history: Vec<Message> = vec![Message {
            role: "user",
            content: task.to_string(),
        }];
        if let Some(session) = self.session {
            session.record(Session::event(
                "task",
                json!({"task": task, "mode": self.mode}),
            ));
        }

        let mut steps = 0usize;
        let mut blocked = 0usize;
        let mut last_action: Option<String> = None;
        let mut repeats = 0usize;

        while steps < self.max_steps {
            steps += 1;
            // Rebuild the system turn so new lessons are visible, and keep the
            // transcript inside a character budget by dropping the oldest
            // observation pairs rather than truncating the task itself.
            let mut messages = vec![Message {
                role: "system",
                content: system_prompt(self.cwd, &self.mode, self.policy.allow_bash, &notes),
            }];
            messages.extend(history.clone());
            while approx_chars(&messages) > 160_000 && messages.len() > 3 {
                messages.remove(1);
            }

            let reply = match self.model.complete(&messages) {
                Ok(reply) => reply,
                Err(e) => {
                    if let Some(session) = self.session {
                        session.record(Session::event("model_error", json!({"error": e.0})));
                    }
                    return Err(format!("model error: {e}"));
                }
            };
            if self.verbose {
                eprintln!("--- step {steps} ---\n{reply}\n");
            }

            let Some((tool, args, thought)) = parse_action(&reply) else {
                let nudge = "Your reply had no tool call. Emit exactly one fenced ```json block \
with \"tool\" and \"args\".";
                history.push(Message {
                    role: "assistant",
                    content: reply.clone(),
                });
                history.push(Message {
                    role: "user",
                    content: format!("OBSERVATION: {nudge}"),
                });
                notes.push("A reply arrived with no tool call; the required format is a single fenced json block.".to_string());
                if let Some(session) = self.session {
                    session.record(Session::event("no_action", json!({"reply": reply})));
                }
                continue;
            };

            let signature = format!("{tool}:{}", args);
            if Some(&signature) == last_action.as_ref() {
                repeats += 1;
                if repeats >= 2 {
                    notes.push(format!(
                        "Repeating the same {tool} call does nothing new; change approach."
                    ));
                }
            } else {
                repeats = 0;
            }
            last_action = Some(signature);

            if let Some(session) = self.session {
                session.record(Session::event(
                    "action",
                    json!({"step": steps, "tool": tool, "args": args, "thought": thought}),
                ));
            }

            let result = tools::execute(&tool, &args, self.cwd, self.policy);
            if result.observation.starts_with("ERROR:") {
                blocked += 1;
                let lesson: String = result
                    .observation
                    .trim_start_matches("ERROR: ")
                    .chars()
                    .take(200)
                    .collect();
                notes.push(lesson);
            }
            if let Some(session) = self.session {
                session.record(Session::event(
                    "observation",
                    json!({"step": steps, "tool": tool, "observation": result.observation}),
                ));
            }
            if self.verbose {
                eprintln!("OBSERVATION:\n{}\n", result.observation);
            }

            if result.finished {
                if let Some(session) = self.session {
                    session.record(Session::event("finished", json!({"steps": steps})));
                }
                return Ok(Outcome {
                    finished: true,
                    summary: result.observation,
                    steps,
                    calls_blocked: blocked,
                });
            }

            history.push(Message {
                role: "assistant",
                content: reply,
            });
            history.push(Message {
                role: "user",
                content: format!("OBSERVATION:\n{}", result.observation),
            });
        }

        if let Some(session) = self.session {
            session.record(Session::event("step_limit", json!({"steps": steps})));
        }
        Ok(Outcome {
            finished: false,
            summary: format!("stopped after {steps} steps without a finish call"),
            steps,
            calls_blocked: blocked,
        })
    }
}
