//! Model adapters.
//!
//! Two of them: an OpenAI-compatible client for real models, and a scripted
//! mock. The mock is not a toy — it is how the agent loop is tested end to end
//! without a credential, by replaying a recorded trajectory of tool calls.

use serde::Deserialize;
use serde_json::Value;

#[derive(Debug)]
pub struct ModelError(pub String);

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: &'static str,
    pub content: String,
}

pub trait Model {
    fn complete(&mut self, messages: &[Message]) -> Result<String, ModelError>;
    fn name(&self) -> &str;
}

// ---------------------------------------------------------------------------
// OpenAI-compatible
// ---------------------------------------------------------------------------

pub struct OpenAiModel {
    pub model: String,
    pub endpoint: String,
    key: String,
    pub temperature: f64,
}

impl OpenAiModel {
    pub fn new(
        model: &str,
        endpoint: Option<&str>,
        key_file: Option<&str>,
        key_env: &str,
    ) -> Result<Self, ModelError> {
        let endpoint = endpoint
            .unwrap_or("https://api.openai.com/v1/chat/completions")
            .to_string();
        let key = std::env::var(key_env)
            .ok()
            .filter(|k| !k.trim().is_empty())
            .or_else(|| {
                key_file.and_then(|p| std::fs::read_to_string(p).ok())
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
            })
            .ok_or_else(|| {
                ModelError(format!(
                    "no credential: set {key_env} or pass --api-key-file <path>"
                ))
            })?;
        Ok(OpenAiModel {
            model: model.to_string(),
            endpoint,
            key,
            temperature: 0.0,
        })
    }
}

impl Model for OpenAiModel {
    fn name(&self) -> &str {
        &self.model
    }

    fn complete(&mut self, messages: &[Message]) -> Result<String, ModelError> {
        let payload = serde_json::json!({
            "model": self.model,
            "temperature": self.temperature,
            "messages": messages.iter().map(|m| serde_json::json!({
                "role": m.role,
                "content": m.content,
            })).collect::<Vec<_>>(),
        });
        let response = ureq::post(&self.endpoint)
            .set("Content-Type", "application/json")
            .set("Authorization", &format!("Bearer {}", self.key))
            .timeout(std::time::Duration::from_secs(180))
            .send_json(payload)
            .map_err(|e| ModelError(format!("request failed: {e}")))?;
        let body: Value = response
            .into_json()
            .map_err(|e| ModelError(format!("invalid JSON from endpoint: {e}")))?;
        body.pointer("/choices/0/message/content")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string())
            .ok_or_else(|| ModelError(format!("no choices[0].message.content in reply: {body}")))
    }
}

// ---------------------------------------------------------------------------
// Scripted mock
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct Script {
    replies: Vec<String>,
}

/// Replays recorded assistant turns, so a test can drive a real trajectory.
pub struct MockModel {
    pub label: String,
    replies: Vec<String>,
    index: usize,
}

impl MockModel {
    pub fn from_file(path: &str) -> Result<Self, ModelError> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| ModelError(format!("cannot read script {path}: {e}")))?;
        let script: Script =
            serde_json::from_str(&text).map_err(|e| ModelError(format!("invalid script: {e}")))?;
        Ok(MockModel {
            label: "mock".to_string(),
            replies: script.replies,
            index: 0,
        })
    }
}

impl Model for MockModel {
    fn name(&self) -> &str {
        &self.label
    }

    fn complete(&mut self, _messages: &[Message]) -> Result<String, ModelError> {
        if self.index >= self.replies.len() {
            // Running out of script is a test bug, not a model failure: say so
            // loudly instead of silently looping.
            return Err(ModelError(format!(
                "mock script exhausted after {} replies",
                self.replies.len()
            )));
        }
        let reply = self.replies[self.index].clone();
        self.index += 1;
        Ok(reply)
    }
}
