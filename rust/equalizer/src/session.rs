//! Session transcript.
//!
//! Append-only JSONL: one line per event, flushed as it happens. A crash mid-run
//! leaves a readable record of what the agent had already done, which is the
//! difference between debugging a failure and guessing at it.

use serde_json::{json, Value};
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub struct Session {
    path: PathBuf,
}

impl Session {
    pub fn new(path: Option<&str>, cwd: &Path) -> Self {
        let path = match path {
            Some(p) => PathBuf::from(p),
            None => {
                let stamp = SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_secs())
                    .unwrap_or(0);
                cwd.join(".equalizer").join(format!("session-{stamp}.jsonl"))
            }
        };
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        Session { path }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn record(&self, event: Value) {
        let mut payload = event;
        if let Some(obj) = payload.as_object_mut() {
            obj.insert("ts".into(), json!(now_millis()));
        }
        if let Ok(mut file) = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.path)
        {
            let _ = writeln!(file, "{payload}");
        }
    }

    pub fn event(kind: &str, extra: Value) -> Value {
        let mut obj = serde_json::Map::new();
        obj.insert("kind".into(), json!(kind));
        if let Some(map) = extra.as_object() {
            for (k, v) in map {
                obj.insert(k.clone(), v.clone());
            }
        }
        Value::Object(obj)
    }
}

fn now_millis() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0)
}
