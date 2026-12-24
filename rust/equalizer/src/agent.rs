//! The Perplexity Agent API driver.
//!
//! Equalizer talks to `POST https://api.perplexity.ai/v1/agent` — the engine
//! Perplexity publishes for builders: pay-as-you-go, no subscription, custom
//! functions the *caller* executes. The harness owns the loop: it declares
//! the tools, runs each `function_call` locally in the working copy, and
//! replays the conversation — function calls, their outputs, and any
//! `thought_signature` fields verbatim — until the model answers.
//!
//! Production-grade behaviour on top of the documented protocol:
//!
//! - a **fallback chain** (`models`, up to 5) so one provider's bad day is
//!   not the run's bad day;
//! - **retry with backoff** on 429 and 5xx — the errors that mean "again
//!   later", never the ones that mean "as written is wrong";
//! - a **cost budget** checked before every request, because a loop that
//!   spends money must be able to stop itself;
//! - **compaction** of old tool outputs when the replayed conversation grows,
//!   keeping the recent steps verbatim;
//! - a stable **`prompt_cache_key`** so the provider can reuse the prefix
//!   across the steps of a run.

use serde_json::{json, Value};
use std::time::{Duration, Instant};

/// Default engine. The model Perplexity's own function-calling documentation
/// builds on; `--model` overrides it, `--effort` replaces the choice with a
/// tuned bundle.
pub const DEFAULT_MODEL: &str = "openai/gpt-6.2-sol";

/// The API accepts at most this many models in a fallback chain.
pub const MAX_MODELS: usize = 5;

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
    /// 429: too fast, or the tier is too low. Retried first.
    RateLimited,
    /// 5xx, DNS, TLS, connection refused. Retried first.
    Unavailable,
    /// The attempt's own wall clock ran out.
    TimedOut,
    /// The local step bound was hit. The API bounds its side with
    /// `max_steps`; this one bounds ours.
    StepBudget,
    /// The cost budget was hit: a loop that spends money must stop itself.
    CostBudget,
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

    /// Which refusals mean "try again later" rather than "wrong as written".
    pub fn retryable(&self) -> bool {
        matches!(self, Stopped::RateLimited | Stopped::Unavailable)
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
            Stopped::CostBudget => "raise --max-cost, or split the task",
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
            Stopped::CostBudget => "CostBudget".into(),
            Stopped::Failed(m) => format!("Failed: {m}"),
        }
    }
}

/// One attempt of the loop.
pub struct Turn<'a> {
    /// The engine, as a fallback chain: one entry sends `model`, more send
    /// `models` and let the API try them in order.
    pub models: &'a [String],
    pub effort: Option<&'a str>,
    pub instructions: &'a str,
    /// The conversation so far, when resuming.
    pub conversation: Vec<Value>,
    /// The new user message for this attempt.
    pub message: &'a str,
    pub tools: &'a [Value],
    /// Bound on tool-calling rounds, enforced on both sides.
    pub max_steps: usize,
    /// Wall clock for the whole attempt.
    pub deadline: Option<Instant>,
    /// Dollar bound for the whole attempt, checked before every request.
    pub max_cost: Option<f64>,
    /// Replay budget: above this, old tool outputs are compacted away.
    pub compact_chars: usize,
    /// How many times a "try again later" refusal is retried, with backoff.
    pub retries: usize,
    /// Stable per-run value sent as `prompt_cache_key`.
    pub cache_key: &'a str,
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

/// Build the request body for the current conversation. Kept separate so the
/// wire shape is unit-testable against the documented contract.
pub fn build_body(turn: &Turn, conversation: &[Value]) -> Value {
    let mut body = json!({
        "input": conversation,
        "tools": turn.tools,
        "max_steps": turn.max_steps,
        "instructions": turn.instructions,
    });
    if turn.models.len() > 1 {
        let chain: Vec<&str> = turn
            .models
            .iter()
            .take(MAX_MODELS)
            .map(String::as_str)
            .collect();
        body["models"] = json!(chain);
    } else if let Some(first) = turn.models.first() {
        body["model"] = json!(first);
    }
    if let Some(effort) = turn.effort {
        body["effort"] = json!(effort);
    }
    if !turn.cache_key.is_empty() {
        body["prompt_cache_key"] = json!(turn.cache_key);
    }
    body
}

/// Replace the oldest tool outputs with a stub until the conversation is
/// under budget, keeping the most recent `keep` outputs verbatim. Returns the
/// characters removed. A compacted output is still marked as such, so the
/// model knows what it no longer sees.
pub fn compact(conversation: &mut Vec<Value>, budget: usize, keep: usize) -> usize {
    let size = |items: &Vec<Value>| {
        serde_json::to_string(items).map(|s| s.len()).unwrap_or(usize::MAX)
    };
    if size(conversation) <= budget {
        return 0;
    }
    let outputs: Vec<usize> = conversation
        .iter()
        .enumerate()
        .filter(|(_, i)| i.get("type").and_then(Value::as_str) == Some("function_call_output"))
        .map(|(n, _)| n)
        .collect();
    let protected: Vec<usize> = outputs.iter().rev().take(keep).cloned().collect();
    let mut removed = 0usize;
    for index in outputs {
        if protected.contains(&index) {
            continue;
        }
        let Some(item) = conversation.get_mut(index) else { continue };
        let Some(output) = item.get("output").and_then(Value::as_str) else {
            continue;
        };
        let length = output.chars().count();
        if length <= 64 {
            continue;
        }
        let note = format!("(compacted: {length} characters of tool output omitted)");
        removed += length - note.chars().count();
        if let Some(field) = item.get_mut("output") {
            *field = json!(note);
        }
        if size(conversation) <= budget {
            break;
        }
    }
    removed
}

/// Drive one attempt to an answer or a named stop.
pub fn run_turn(turn: &Turn) -> TurnOutcome {
    let started = Instant::now();
    let key = match api_key() {
        Some(k) => k,
        None => return no_key(started),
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
            return stopped(&mut outcome, Stopped::StepBudget, &format!(
                "the attempt passed its {}-step bound", turn.max_steps
            ), started);
        }
        if let Some(deadline) = turn.deadline {
            if Instant::now() >= deadline {
                return stopped(&mut outcome, Stopped::TimedOut, "the attempt ran out of time", started);
            }
        }
        if let Some(max_cost) = turn.max_cost {
            if outcome.cost >= max_cost {
                return stopped(&mut outcome, Stopped::CostBudget, &format!(
                    "the attempt passed its ${max_cost:.4} cost bound", 
                ), started);
            }
        }

        // Compaction happens before the request, on the replayed
        // conversation: old tool outputs are the bulk of the tokens.
        let removed = compact(&mut outcome.conversation, turn.compact_chars, 4);
        if removed > 0 {
            outcome.events.push(json!({
                "type": "compact",
                "characters_removed": removed,
            }));
        }

        let body = build_body(turn, &outcome.conversation);
        let remaining = turn
            .deadline
            .map(|d| d.saturating_duration_since(Instant::now()).max(Duration::from_millis(1)))
            .unwrap_or(Duration::from_secs(600));

        let response = send_with_retries(&agent, &key, &body, remaining, turn, &mut outcome, started);
        let response = match response {
            Some(value) => value,
            None => return outcome_after_stop(outcome, started),
        };

        let parsed = response;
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

/// Send the request, retrying the "again later" failures with backoff.
/// Returns the parsed response on success, or records the stop and returns
/// None when the attempt is over.
fn send_with_retries(
    agent: &ureq::Agent,
    key: &str,
    body: &Value,
    per_request: Duration,
    turn: &Turn,
    outcome: &mut TurnOutcome,
    started: Instant,
) -> Option<Value> {
    let mut attempt = 0usize;
    loop {
        match send_once(agent, key, body, per_request) {
            Ok(value) => return Some(value),
            Err(stopped) => {
                if !stopped.retryable() || attempt >= turn.retries {
                    outcome.stopped = stopped.clone();
                    outcome.answer = refusal_note(&stopped);
                    return None;
                }
                let backoff = Duration::from_secs(1u64 << attempt.min(4));
                // The wall clock still rules: never sleep past the deadline.
                if let Some(deadline) = turn.deadline {
                    let now = Instant::now();
                    if now + backoff >= deadline {
                        outcome.stopped = Stopped::TimedOut;
                        outcome.answer = "the attempt ran out of time while waiting to retry".into();
                        return None;
                    }
                }
                outcome.events.push(json!({
                    "type": "retry",
                    "attempt": attempt + 1,
                    "after_seconds": backoff.as_secs(),
                    "reason": stopped.name(),
                }));
                std::thread::sleep(backoff);
                attempt += 1;
                let _ = started;
            }
        }
    }
}

fn send_once(
    agent: &ureq::Agent,
    key: &str,
    body: &Value,
    timeout: Duration,
) -> Result<Value, Stopped> {
    match agent
        .post(&endpoint())
        .timeout(timeout)
        .set("Authorization", &format!("Bearer {key}"))
        .send_json(body)
    {
        Ok(response) => match response.into_json::<Value>() {
            Ok(value) => Ok(value),
            Err(e) => Err(Stopped::Failed(format!("the API's reply was not JSON: {e}"))),
        },
        Err(ureq::Error::Status(code, resp)) => {
            let message = resp
                .into_string()
                .ok()
                .and_then(|text| error_message(&text))
                .unwrap_or_else(|| format!("HTTP {code}"));
            Err(Stopped::from_status(code, &message))
        }
        Err(ureq::Error::Transport(_)) => Err(Stopped::Unavailable),
    }
}

/// The message a refusal leaves in the answer field.
fn refusal_note(stopped: &Stopped) -> String {
    match stopped {
        Stopped::RateLimited => "rate limited and the retry budget is spent".into(),
        Stopped::Unavailable => "the API stayed unreachable for the whole retry budget".into(),
        other => other.name(),
    }
}

fn no_key(started: Instant) -> TurnOutcome {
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
    outcome
}

fn stopped(
    outcome: &mut TurnOutcome,
    why: Stopped,
    note: &str,
    started: Instant,
) -> TurnOutcome {
    outcome.stopped = why;
    outcome.answer = note.to_string();
    outcome.duration = started.elapsed();
    outcome.clone()
}

fn outcome_after_stop(mut outcome: TurnOutcome, started: Instant) -> TurnOutcome {
    outcome.duration = started.elapsed();
    outcome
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

    fn turn<'a>(models: &'a [String]) -> Turn<'a> {
        Turn {
            models,
            effort: None,
            instructions: "be brief",
            conversation: Vec::new(),
            message: "go",
            tools: &[],
            max_steps: 40,
            deadline: None,
            max_cost: None,
            compact_chars: 60_000,
            retries: 2,
            cache_key: "run-1",
        }
    }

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
            Stopped::CostBudget,
            Stopped::Failed("x".into()),
        ] {
            assert!(!s.remedy().is_empty(), "{s:?} needs a remedy");
            assert!(!s.ok());
        }
        assert!(Stopped::Finished.ok());
    }

    #[test]
    fn only_again_later_failures_are_retryable() {
        assert!(Stopped::RateLimited.retryable());
        assert!(Stopped::Unavailable.retryable());
        assert!(!Stopped::SignedOut.retryable());
        assert!(!Stopped::OutOfCredits.retryable());
        assert!(!Stopped::Failed("HTTP 400".into()).retryable());
        assert!(!Stopped::TimedOut.retryable());
        assert!(!Stopped::StepBudget.retryable());
        assert!(!Stopped::CostBudget.retryable());
    }

    #[test]
    fn one_model_sends_model_a_chain_sends_models() {
        let single = vec!["openai/gpt-6.2-sol".to_string()];
        let body = build_body(&turn(&single), &[]);
        assert_eq!(body["model"], "openai/gpt-6.2-sol");
        assert!(body.get("models").is_none());

        let chain = vec![
            "openai/gpt-6.2-sol".to_string(),
            "anthropic/claude-sonnet-5-6".to_string(),
        ];
        let body = build_body(&turn(&chain), &[]);
        assert!(body.get("model").is_none());
        assert_eq!(
            body["models"],
            json!(["openai/gpt-6.2-sol", "anthropic/claude-sonnet-5-6"])
        );
    }

    #[test]
    fn the_chain_is_capped_at_five() {
        let six: Vec<String> = (1..=6).map(|n| format!("provider/model-{n}")).collect();
        let body = build_body(&turn(&six), &[]);
        assert_eq!(body["models"].as_array().unwrap().len(), MAX_MODELS);
    }

    #[test]
    fn effort_and_cache_key_ride_along() {
        let single = vec!["openai/gpt-6.2-sol".to_string()];
        let mut t = turn(&single);
        t.effort = Some("xhigh");
        let body = build_body(&t, &[]);
        assert_eq!(body["effort"], "xhigh");
        assert_eq!(body["prompt_cache_key"], "run-1");
        assert_eq!(body["max_steps"], 40);
        assert_eq!(body["instructions"], "be brief");
    }

    #[test]
    fn a_short_chain_is_not_a_chain() {
        let empty: Vec<String> = Vec::new();
        let body = build_body(&turn(&empty), &[]);
        assert!(body.get("model").is_none(), "no models, no model field");
    }

    #[test]
    fn compaction_stubs_old_outputs_and_keeps_recent_ones() {
        let mut conversation = Vec::new();
        for n in 0..8 {
            conversation.push(json!({"type": "function_call", "call_id": format!("c{n}")}));
            conversation.push(json!({
                "type": "function_call_output",
                "call_id": format!("c{n}"),
                "output": "x".repeat(5_000),
            }));
        }
        let size_before = serde_json::to_string(&conversation).unwrap().len();
        let removed = compact(&mut conversation, 20_000, 4);
        assert!(removed > 0);
        let size_after = serde_json::to_string(&conversation).unwrap().len();
        assert!(size_after < size_before, "{size_after} vs {size_before}");
        // The four most recent outputs survive verbatim.
        let intact = conversation
            .iter()
            .filter(|i| {
                i["type"] == "function_call_output"
                    && i["output"].as_str().map(|o| o.contains("xxxx")).unwrap_or(false)
            })
            .count();
        assert_eq!(intact, 4);
        // The stub says what happened.
        let stubbed = conversation
            .iter()
            .filter(|i| {
                i["type"] == "function_call_output"
                    && i["output"].as_str().map(|o| o.starts_with("(compacted:")).unwrap_or(false)
            })
            .count();
        assert!(stubbed >= 1, "old outputs must be compacted");
    }

    #[test]
    fn compaction_leaves_small_conversations_alone() {
        let mut conversation = vec![json!({
            "type": "message",
            "role": "user",
            "content": "hello",
        })];
        assert_eq!(compact(&mut conversation, 1_000_000, 4), 0);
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
