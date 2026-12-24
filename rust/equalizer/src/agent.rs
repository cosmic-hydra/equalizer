//! The Perplexity Agent API driver.
//!
//! Equalizer talks to `POST https://api.perplexity.ai/v1/agent` — the engine
//! Perplexity publishes for builders: pay-as-you-go, no subscription, custom
//! functions the *caller* executes. The harness owns the loop: it declares
//! the tools, runs each `function_call` locally in the working copy, and
//! replays the conversation — function calls, their outputs, and any
//! `thought_signature` fields verbatim — until the model answers.
//!
//! Every way the API can refuse is mapped to a `Stopped` with a remedy, the
//! same contract the pipeline has always consumed: a stop is named, not
//! numbered.

use serde_json::{json, Value};
use std::time::{Duration, Instant};

/// Default engine. The model Perplexity's own function-calling documentation
/// builds on; `--model` overrides it, `--effort` replaces the choice with a
/// tuned bundle.
pub const DEFAULT_MODEL: &str = "openai/gpt-6.2-sol";

/// Where the Agent API lives. `EQUALIZER_API_URL` overrides it, which is how
/// the integration tests drive the real binary against a stub server.
pub fn endpoint() -> String {
    std::env::var("EQUALIZER_API_URL")
        .ok()
        .filter(|u| !u.trim().is_empty())
        .unwrap_or_else(|| "https://api.perplexity.ai/v1/agent".to_string())
}

/// The API key, from `EQUALIZER_API_KEY` or the documented
/// `PERPLEXITY_API_KEY`. Never printed, never recorded.
pub fn api_key() -> Option<String> {
    std::env::var("EQUALIZER_API_KEY")
        .ok()
        .filter(|k| !k.trim().is_empty())
        .or_else(|| {
            std::env::var("PERPLEXITY_API_KEY")
                .ok()
                .filter(|k| !k.trim().is_empty())
        })
}

/// Why a run stopped. HTTP statuses are interpreted, not forwarded.
#[derive(Debug, Clone, PartialEq)]
pub enum Stopped {
    Finished,
    /// 401 or 403, or no key in the environment.
    SignedOut,
    /// 402: the key is valid but the balance is not.
    OutOfCredits,
    /// 429: too fast, or the tier is too low.
    RateLimited,
    /// 5xx, DNS, TLS, connection refused.
    Unavailable,
    /// The attempt's own wall clock ran out.
    TimedOut,
    /// The local step bound was hit. The API bounds its side with
    /// `max_steps`; this one bounds ours, so a billable runaway is impossible
    /// even if the server side ever changes.
    StepBudget,
    /// Any other refusal, with the API's own message.
    Failed(String),
}

impl Stopped {
    pub fn from_status(status: u16, message: &str) -> Stopped {
        match status {
            401 | 403 => Stopped::SignedOut,
            402 => Stopped::OutOfCredits,
            429 => Stopped::RateLimited,
            500..=599 => Stopped::Unavailable,
            other => Stopped::Failed(format!("HTTP {other}: {message}")),
        }
    }

    /// What the operator should do about it.
    pub fn remedy(&self) -> &'static str {
        match self {
            Stopped::Finished => "nothing to do",
            Stopped::SignedOut => {
                "no API key, or the key was refused: generate one at \
                 perplexity.ai/account/api and export PERPLEXITY_API_KEY"
            }
            Stopped::OutOfCredits => {
                "the account is out of credit: top up at perplexity.ai/account/api"
            }
            Stopped::RateLimited => "rate limited: retry later, or lower the model or effort",
            Stopped::Unavailable => "the API is unreachable or having a bad time; retry later",
            Stopped::TimedOut => "raise --timeout, or split the task",
            Stopped::StepBudget => "raise --max-steps, or split the task",
            Stopped::Failed(_) => "read the message; the API refused the request as written",
        }
    }

    pub fn ok(&self) -> bool {
        matches!(self, Stopped::Finished)
    }

    pub fn name(&self) -> String {
        match self {
            Stopped::Finished => "Finished".into(),
            Stopped::SignedOut => "SignedOut".into(),
            Stopped::OutOfCredits => "OutOfCredits".into(),
            Stopped::RateLimited => "RateLimited".into(),
            Stopped::Unavailable => "Unavailable".into(),
            Stopped::TimedOut => "TimedOut".into(),
            Stopped::StepBudget => "StepBudget".into(),
            Stopped::Failed(m) => format!("Failed: {m}"),
        }
    }
}

/// One attempt of the loop.
pub struct Turn<'a> {
    pub model: Option<&'a str>,
    pub effort: Option<&'a str>,
    pub instructions: &'a str,
    /// The conversation so far, when resuming.
    pub conversation: Vec<Value>,
    /// The new user message for this attempt.
    pub message: &'a str,
    pub tools: &'a [Value],
    /// Bound on tool-calling rounds, enforced on both sides: passed to the
    /// API as `max_steps`, and counted locally with a small margin for the
    /// API's documented answer-only turn.
    pub max_steps: usize,
    /// Wall clock for the whole attempt.
    pub deadline: Option<Instant>,
}

#[derive(Debug, Clone)]
pub struct TurnOutcome {
    pub stopped: Stopped,
    pub answer: String,
    /// The full conversation after the attempt, ready to persist or resume.
    pub conversation: Vec<Value>,
    /// One JSON object per API request: the step's tool calls and usage.
    pub events: Vec<Value>,
    pub steps: usize,
    pub tool_calls: usize,
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cost: f64,
    pub duration: Duration,
}

/// Drive one attempt to an answer or a named stop.
pub fn run_turn(turn: &Turn) -> TurnOutcome {
    let started = Instant::now();
    let key = match api_key() {
        Some(k) => k,
        None => {
            let mut outcome = TurnOutcome {
                stopped: Stopped::SignedOut,
                answer: "no API key in the environment".to_string(),
                conversation: Vec::new(),
                events: Vec::new(),
                steps: 0,
                tool_calls: 0,
                input_tokens: 0,
                output_tokens: 0,
                cost: 0.0,
                duration: started.elapsed(),
            };
            outcome.events.push(json!({
                "type": "turn.usage",
                "steps": 0,
                "tool_calls": 0,
                "input_tokens": 0,
                "output_tokens": 0,
                "total_cost": 0.0,
            }));
            return outcome;
        }
    };

    let mut conversation = turn.conversation.clone();
    conversation.push(json!({
        "type": "message",
        "role": "user",
        "content": turn.message,
    }));

    let mut outcome = TurnOutcome {
        stopped: Stopped::Finished,
        answer: String::new(),
        conversation: conversation.clone(),
        events: Vec::new(),
        steps: 0,
        tool_calls: 0,
        input_tokens: 0,
        output_tokens: 0,
        cost: 0.0,
        duration: Duration::ZERO,
    };
    // The API may spend its step budget and still owe one answer-only turn,
    // so the local bound is the requested budget plus a small margin.
    let local_bound = turn.max_steps.saturating_add(2).max(1);

    let agent = ureq::AgentBuilder::new().build();

    loop {
        if outcome.steps >= local_bound {
            return stopped_outcome(
                &mut outcome,
                Stopped::StepBudget,
                &format!("the attempt passed its {}-step bound", turn.max_steps),
                started,
            );
        }
        if let Some(deadline) = turn.deadline {
            if Instant::now() >= deadline {
                return stopped_outcome(
                    &mut outcome,
                    Stopped::TimedOut,
                    "the attempt ran out of time",
                    started,
                );
            }
        }

        let mut body = json!({
            "input": outcome.conversation,
            "tools": turn.tools,
            "max_steps": turn.max_steps,
            "instructions": turn.instructions,
        });
        if let Some(model) = turn.model {
            body["model"] = json!(model);
        }
        if let Some(effort) = turn.effort {
            body["effort"] = json!(effort);
        }

        let remaining = turn
            .deadline
            .map(|d| d.saturating_duration_since(Instant::now()).max(Duration::from_millis(1)))
            .unwrap_or(Duration::from_secs(600));

        let response = match agent
            .post(&endpoint())
            .timeout(remaining)
            .set("Authorization", &format!("Bearer {key}"))
            .send_json(&body)
        {
            Ok(r) => r,
            Err(ureq::Error::Status(code, resp)) => {
                let message = resp
                    .into_string()
                    .ok()
                    .and_then(|text| error_message(&text))
                    .unwrap_or_else(|| format!("HTTP {code}"));
                let stopped = Stopped::from_status(code, &message);
                return stopped_outcome(&mut outcome, stopped, &message, started);
            }
            Err(ureq::Error::Transport(t)) => {
                let detail = t.message().unwrap_or("no detail");
                let note = format!("could not reach the Agent API: {detail}");
                return stopped_outcome(&mut outcome, Stopped::Unavailable, &note, started);
            }
        };

        let parsed: Value = match response.into_json() {
            Ok(v) => v,
            Err(e) => {
                let note = format!("the API's reply was not JSON: {e}");
                return stopped_outcome(
                    &mut outcome,
                    Stopped::Failed("unparseable response".into()),
                    &note,
                    started,
                );
            }
        };

        outcome.steps += 1;
        outcome.input_tokens +=
            parsed.pointer("/usage/input_tokens").and_then(Value::as_u64).unwrap_or(0);
        outcome.output_tokens +=
            parsed.pointer("/usage/output_tokens").and_then(Value::as_u64).unwrap_or(0);
        outcome.cost += parsed
            .pointer("/usage/cost/total_cost")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);

        let output = parsed
            .get("output")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();

        // Replay the model's items verbatim — ids, `thought_signature`, any
        // field the docs add later — exactly as the documented pattern does.
        for item in &output {
            outcome.conversation.push(item.clone());
        }

        let calls: Vec<&Value> = output
            .iter()
            .filter(|i| i.get("type").and_then(Value::as_str) == Some("function_call"))
            .collect();

        outcome.events.push(json!({
            "type": "step",
            "index": outcome.steps,
            "tool_calls": calls.iter().map(|c| json!({
                "name": c.get("name").and_then(Value::as_str),
                "arguments": c.get("arguments").and_then(Value::as_str),
            })).collect::<Vec<_>>(),
            "usage": {
                "input_tokens": parsed.pointer("/usage/input_tokens").and_then(Value::as_u64),
                "output_tokens": parsed.pointer("/usage/output_tokens").and_then(Value::as_u64),
                "total_cost": parsed.pointer("/usage/cost/total_cost").and_then(Value::as_f64),
            },
        }));

        if calls.is_empty() {
            outcome.answer = answer_text(&output);
            outcome.duration = started.elapsed();
            outcome.events.push(json!({
                "type": "turn.usage",
                "steps": outcome.steps,
                "tool_calls": outcome.tool_calls,
                "input_tokens": outcome.input_tokens,
                "output_tokens": outcome.output_tokens,
                "total_cost": outcome.cost,
            }));
            return outcome;
        }

        for call in calls {
            outcome.tool_calls += 1;
            let call_id = call.get("call_id").and_then(Value::as_str).unwrap_or("");
            let name = call.get("name").and_then(Value::as_str).unwrap_or("");
            let arguments = call.get("arguments").and_then(Value::as_str).unwrap_or("{}");
            let result = crate::tools::execute(name, arguments);
            outcome.conversation.push(json!({
                "type": "function_call_output",
                "call_id": call_id,
                "output": result,
            }));
        }
    }
}

/// Fill in a non-finished outcome and hand it back.
fn stopped_outcome(
    outcome: &mut TurnOutcome,
    stopped: Stopped,
    note: &str,
    started: Instant,
) -> TurnOutcome {
    outcome.stopped = stopped;
    outcome.answer = note.to_string();
    outcome.duration = started.elapsed();
    outcome.clone()
}

/// The final answer: every `output_text` of every message item, joined.
fn answer_text(output: &[Value]) -> String {
    let mut parts = Vec::new();
    for item in output {
        if item.get("type").and_then(Value::as_str) != Some("message") {
            continue;
        }
        if let Some(content) = item.get("content").and_then(Value::as_array) {
            for piece in content {
                if piece.get("type").and_then(Value::as_str) == Some("output_text") {
                    if let Some(text) = piece.get("text").and_then(Value::as_str) {
                        parts.push(text.to_string());
                    }
                }
            }
        }
    }
    parts.join("\n")
}

/// The API's error bodies look like `{"error":{"message":"…","type":…}}`.
fn error_message(body: &str) -> Option<String> {
    serde_json::from_str::<Value>(body)
        .ok()?
        .pointer("/error/message")
        .and_then(Value::as_str)
        .map(str::to_string)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn statuses_map_to_named_stops_with_remedies() {
        assert_eq!(Stopped::from_status(401, "bad key"), Stopped::SignedOut);
        assert_eq!(Stopped::from_status(403, "no"), Stopped::SignedOut);
        assert_eq!(Stopped::from_status(402, "no money"), Stopped::OutOfCredits);
        assert_eq!(Stopped::from_status(429, "slow down"), Stopped::RateLimited);
        assert_eq!(Stopped::from_status(503, "down"), Stopped::Unavailable);
        assert_eq!(
            Stopped::from_status(400, "validation failed"),
            Stopped::Failed("HTTP 400: validation failed".into())
        );
        for s in [
            Stopped::SignedOut,
            Stopped::OutOfCredits,
            Stopped::RateLimited,
            Stopped::Unavailable,
            Stopped::TimedOut,
            Stopped::StepBudget,
            Stopped::Failed("x".into()),
        ] {
            assert!(!s.remedy().is_empty(), "{s:?} needs a remedy");
            assert!(!s.ok());
        }
        assert!(Stopped::Finished.ok());
    }

    #[test]
    fn signed_out_remedy_names_the_key_source() {
        assert!(Stopped::SignedOut.remedy().contains("PERPLEXITY_API_KEY"));
    }

    #[test]
    fn out_of_credits_remedy_names_the_account_page() {
        assert!(Stopped::OutOfCredits.remedy().contains("perplexity.ai/account/api"));
    }

    #[test]
    fn answer_text_joins_message_output_only() {
        let output = vec![
            json!({"type": "reasoning", "text": "thinking"}),
            json!({"type": "message", "content": [
                {"type": "output_text", "text": "fixed the parser"},
            ]}),
        ];
        assert_eq!(answer_text(&output), "fixed the parser");
    }

    #[test]
    fn answer_text_on_empty_output_is_empty() {
        assert_eq!(answer_text(&[]), "");
    }

    #[test]
    fn error_message_reads_the_documented_shape() {
        let body = r#"{"error":{"message":"validation failed: tools[0]","type":"invalid_request","code":400}}"#;
        assert_eq!(
            error_message(body).as_deref(),
            Some("validation failed: tools[0]")
        );
        assert_eq!(error_message("not json"), None);
    }
}
