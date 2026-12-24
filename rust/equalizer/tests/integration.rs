//! End-to-end tests for the harness.
//!
//! A real Agent API run costs money, so these tests put a **stub** server on
//! 127.0.0.1 and point the real binary at it with `EQUALIZER_API_URL`. The
//! stub speaks the documented surface — POST /v1/agent with `model`,
//! `instructions`, `input`, `tools`, `max_steps`, and responses with an
//! `output` array of `function_call` and `message` items plus `usage` — which
//! is exactly the contract the driver codes against. The loop, the local tool
//! execution, the resume behaviour, and every failure class are exercised
//! without spending anything, and the contract is pinned: if the Agent API
//! changes shape, the driver breaks here first.

use serde_json::{json, Value};
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Output};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

static COUNTER: AtomicU32 = AtomicU32::new(0);

const STUB: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/stub_agent_api.py");

/// A scripted 200 response: a plain assistant message.
fn msg(text: &str, n: usize) -> Value {
    json!({
        "id": format!("resp_{n}"),
        "output": [{
            "id": format!("msg_{n}"),
            "type": "message",
            "role": "assistant",
            "status": "completed",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }],
        "usage": {
            "input_tokens": 20,
            "output_tokens": 7,
            "cost": {"total_cost": 0.0002},
        },
    })
}

/// A scripted 200 response: one function call the driver must execute.
fn call(name: &str, arguments: Value, call_id: &str, n: usize) -> Value {
    json!({
        "id": format!("resp_{n}"),
        "output": [{
            "id": format!("fc_{n}"),
            "type": "function_call",
            "call_id": call_id,
            "name": name,
            "arguments": arguments.to_string(),
            "status": "completed",
        }],
        "usage": {"input_tokens": 30, "output_tokens": 9, "cost": {"total_cost": 0.0003}},
    })
}

/// A scripted refusal with an HTTP status.
fn refusal(status: u16, error: &str) -> Value {
    json!({"status": status, "error": error})
}

struct Sandbox {
    root: PathBuf,
    work: PathBuf,
    log: PathBuf,
    server: Option<Child>,
    url: String,
}

impl Sandbox {
    /// A working copy plus a stub API server running a script.
    fn new(tag: &str, script: Vec<Value>) -> Sandbox {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let root = std::env::temp_dir().join(format!("equalizer-it-{tag}-{n}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let work = root.join("work");
        fs::create_dir_all(&work).unwrap();
        let log = root.join("stub.log");
        let script_path = root.join("script.json");
        fs::write(&script_path, Value::Array(script).to_string()).unwrap();

        let ready = root.join("ready.txt");
        let server = Command::new("python3")
            .arg(STUB)
            .env("STUB_LOG", &log)
            .env("STUB_SCRIPT", &script_path)
            .env("STUB_READY", &ready)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .spawn()
            .expect("python3 must be available to run the stub server");

        let started = Instant::now();
        let port = loop {
            if let Ok(text) = fs::read_to_string(&ready) {
                if let Some(port) = text.trim().strip_prefix("READY ") {
                    break port.to_string();
                }
            }
            assert!(
                started.elapsed() < Duration::from_secs(15),
                "stub server never became ready"
            );
            std::thread::sleep(Duration::from_millis(25));
        };

        Sandbox {
            root,
            work,
            log,
            server: Some(server),
            url: format!("http://127.0.0.1:{port}/v1/agent"),
        }
    }

    /// Run the binary with the stub endpoint and a dummy key.
    fn run(&self, args: &[&str]) -> Output {
        self.run_opt(args, true)
    }

    fn run_opt(&self, args: &[&str], with_key: bool) -> Output {
        let mut command = Command::new(env!("CARGO_BIN_EXE_equalizer"));
        command
            .args(args)
            .current_dir(&self.work)
            .env("EQUALIZER_API_URL", &self.url)
            .env_remove("PERPLEXITY_API_KEY");
        if with_key {
            command.env("EQUALIZER_API_KEY", "pplx-stub-key");
        } else {
            command.env_remove("EQUALIZER_API_KEY");
        }
        command.output().expect("equalizer binary must run")
    }

    /// Every request body the stub received, in order.
    fn requests(&self) -> Vec<Value> {
        let text = fs::read_to_string(&self.log).unwrap_or_default();
        text.lines()
            .filter(|l| !l.trim().is_empty())
            .filter_map(|l| serde_json::from_str(l).ok())
            .collect()
    }

    /// The `input` array of the n-th request (0-based).
    fn input_of(&self, n: usize) -> Vec<Value> {
        self.requests()[n]["input"].as_array().cloned().unwrap_or_default()
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        if let Some(mut child) = self.server.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn read_report(path: &Path) -> Value {
    let text = fs::read_to_string(path).unwrap();
    serde_json::from_str(&text).unwrap()
}

fn report_path(sb: &Sandbox) -> PathBuf {
    sb.work.join("report.json")
}

fn init_pack(sb: &Sandbox) {
    let out = sb.run(&["init"]);
    assert!(
        out.status.success(),
        "init must succeed: {}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn runs_a_task_executes_tool_calls_and_verifies() {
    let sb = Sandbox::new(
        "tool-loop",
        vec![
            call("bash", json!({"command": "echo hello > made.txt"}), "call_1", 1),
            msg("created made.txt", 2),
        ],
    );
    let out = sb.run(&[
        "run",
        "-p",
        "create made.txt",
        "--test",
        "test -f made.txt",
        "--out",
        "report.json",
    ]);
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(out.status.success(), "exit {}, output:\n{text}", out.status.code().unwrap_or(-1));

    // The tool ran locally in the working copy.
    assert!(sb.work.join("made.txt").is_file());
    assert_eq!(fs::read_to_string(sb.work.join("made.txt")).unwrap().trim(), "hello");

    // Two API requests: the call, then the continuation with its output.
    let requests = sb.requests();
    assert_eq!(requests.len(), 2, "expected a call step and an answer step");
    let continuation = sb.input_of(1);
    let kinds: Vec<&str> = continuation
        .iter()
        .map(|i| i["type"].as_str().unwrap_or(""))
        .collect();
    assert_eq!(kinds, vec!["message", "function_call", "function_call_output"]);
    assert_eq!(continuation[1]["name"], "bash");
    assert_eq!(continuation[1]["call_id"], "call_1");
    let output = serde_json::from_str::<Value>(continuation[2]["output"].as_str().unwrap()).unwrap();
    assert_eq!(output["ok"], true, "the bash result is the tool's JSON: {output}");

    // The request carried the documented shape.
    assert_eq!(requests[0]["max_steps"], 40);
    assert_eq!(requests[0]["model"], "openai/gpt-6.2-sol");
    assert!(requests[0]["instructions"].as_str().unwrap().contains("Never edit a test"));
    let names: Vec<&str> = requests[0]["tools"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["name"].as_str().unwrap())
        .collect();
    assert_eq!(names, vec!["bash", "grep", "glob", "read_file", "write_file", "edit_file"]);

    let report = read_report(&report_path(&sb));
    assert_eq!(report["verified"], true);
    assert_eq!(report["success"], true);
    assert_eq!(report["attempts_used"], 1);
    assert_eq!(report["attempts"][0]["steps"], 2);
    assert_eq!(report["attempts"][0]["tool_calls"], 1);
    assert!(report["conversation"].is_string());
}

#[test]
fn no_test_means_finished_but_not_verified() {
    let sb = Sandbox::new("no-test", vec![msg("all done", 1)]);
    let out = sb.run(&["run", "-p", "do the thing", "--out", "report.json"]);
    assert!(out.status.success());
    let report = read_report(&report_path(&sb));
    assert_eq!(report["success"], true);
    assert_eq!(report["verified"], false);
    assert_eq!(report["stopped"], "Finished");
}

#[test]
fn a_red_verification_resumes_the_same_conversation_until_green() {
    let sb = Sandbox::new(
        "resume",
        vec![
            msg("I considered it", 1),
            call("bash", json!({"command": "touch flag.txt"}), "call_2", 2),
            msg("created the flag file", 3),
        ],
    );
    let out = sb.run(&[
        "run",
        "-p",
        "create flag.txt",
        "--test",
        "sh -c 'if [ ! -f flag.txt ]; then echo \"error: flag.txt is missing\" >&2; exit 1; fi'",
        "--attempts",
        "3",
        "--out",
        "report.json",
    ]);
    assert!(out.status.success());
    let report = read_report(&report_path(&sb));
    assert_eq!(report["attempts_used"], 2, "first attempt red, second green");
    assert_eq!(report["verified"], true);

    // Three API requests: attempt 1's answer, attempt 2's call, its answer.
    assert_eq!(sb.requests().len(), 3);

    // The follow-up is a new user message in the same conversation, and the
    // model still sees its own prior answer.
    let attempt2 = sb.input_of(1);
    let has_prior = attempt2
        .iter()
        .any(|i| i["content"].is_array() && i["content"][0]["text"] == "I considered it");
    assert!(has_prior, "attempt 2 must continue attempt 1's conversation");
    let user = attempt2.last().unwrap();
    assert_eq!(user["type"], "message");
    let message = user["content"].as_str().unwrap();
    assert!(message.contains("The verification command failed"), "{message}");
    assert!(message.contains("error: flag.txt is missing"), "{message}");
    assert!(message.contains("First error"), "{message}");
}

#[test]
fn the_attempt_budget_is_reported_when_exhausted() {
    let sb = Sandbox::new("budget", vec![msg("nothing yet", 1), msg("still nothing", 2)]);
    let out = sb.run(&[
        "run",
        "-p",
        "do it",
        "--test",
        "false",
        "--attempts",
        "2",
        "--out",
        "report.json",
    ]);
    assert_eq!(out.status.code(), Some(1));
    let report = read_report(&report_path(&sb));
    assert_eq!(report["attempts_used"], 2);
    assert_eq!(report["verified"], false);
    assert_eq!(report["success"], false);
    assert!(report["remedy"].as_str().unwrap().contains("still failing"));
}

#[test]
fn api_refusals_are_named_with_remedies() {
    // Retries are disabled here so each refusal is observed on its own;
    // the retry behaviour has its own test below.
    for (status, stopped, remedy) in [
        (401u16, "SignedOut", "PERPLEXITY_API_KEY"),
        (402, "OutOfCredits", "account/api"),
        (429, "RateLimited", "rate limited"),
        (500, "Unavailable", "unreachable"),
    ] {
        let sb = Sandbox::new("refusal", vec![refusal(status, "stub refusal")]);
        let out = sb.run(&["run", "-p", "x", "--out", "report.json", "--retries", "0"]);
        assert_eq!(
            out.status.code(),
            Some(3),
            "status {status} must exit 3, not retry"
        );
        let report = read_report(&report_path(&sb));
        assert_eq!(report["stopped"], stopped, "status {status}");
        assert_eq!(report["attempts_used"], 1, "a refusal is never retried");
        assert!(report["remedy"].as_str().unwrap().contains(remedy));
        assert_eq!(sb.requests().len(), 1, "a refusal is never retried");
    }
}

#[test]
fn again_later_failures_are_retried_with_backoff() {
    // The first attempt is refused with 500, the retry succeeds.
    let sb = Sandbox::new(
        "retry",
        vec![refusal(500, "stub hiccup"), msg("recovered", 1)],
    );
    let out = sb.run(&[
        "run",
        "-p",
        "x",
        "--out",
        "report.json",
        "--events",
        "events.ndjson",
    ]);
    assert!(out.status.success(), "the retry must recover: {}", String::from_utf8_lossy(&out.stderr));
    let report = read_report(&report_path(&sb));
    assert_eq!(report["stopped"], "Finished");
    assert_eq!(sb.requests().len(), 2, "one refusal, one retry, one answer");
    let events = fs::read_to_string(sb.work.join("events.ndjson")).unwrap();
    let retried: Vec<Value> = events
        .lines()
        .filter_map(|l| serde_json::from_str::<Value>(l).ok())
        .filter(|e| e["type"] == "retry")
        .collect();
    assert_eq!(retried.len(), 1, "one retry event: {events}");
    assert_eq!(retried[0]["reason"], "Unavailable");
    assert_eq!(retried[0]["after_seconds"], 1, "exponential backoff starts at 1s");
}

#[test]
fn the_retry_budget_is_spent_not_exceeded() {
    // Always 500, default retries (2): three requests, then a named stop.
    let sb = Sandbox::new(
        "retry-budget",
        vec![refusal(500, "down"), refusal(500, "down"), refusal(500, "down")],
    );
    let out = sb.run(&["run", "-p", "x", "--out", "report.json"]);
    assert_eq!(out.status.code(), Some(3));
    let report = read_report(&report_path(&sb));
    assert_eq!(report["stopped"], "Unavailable");
    assert_eq!(sb.requests().len(), 3, "1 + 2 retries");
}

#[test]
fn a_missing_key_is_signed_out_before_anything_is_sent() {
    let sb = Sandbox::new("no-key", vec![msg("never reached", 1)]);
    let out = sb.run_opt(&["run", "-p", "x", "--out", "report.json"], false);
    assert_eq!(out.status.code(), Some(3));
    let report = read_report(&report_path(&sb));
    assert_eq!(report["stopped"], "SignedOut");
    assert!(report["remedy"].as_str().unwrap().contains("perplexity.ai/account/api"));
    assert!(sb.requests().is_empty(), "no request may leave without a key");
}

#[test]
fn the_local_step_bound_stops_a_runaway_loop() {
    // The stub never answers, only calls. The driver must stop on its own.
    let script: Vec<Value> = (1..=10)
        .map(|n| call("bash", json!({"command": "true"}), &format!("call_{n}"), n))
        .collect();
    let sb = Sandbox::new("runaway", script);
    let out = sb.run(&[
        "run",
        "-p",
        "loop forever",
        "--test",
        "false",
        "--max-steps",
        "2",
        "--out",
        "report.json",
    ]);
    assert_eq!(out.status.code(), Some(3));
    let report = read_report(&report_path(&sb));
    assert_eq!(report["stopped"], "StepBudget");
    assert!(report["remedy"].as_str().unwrap().contains("--max-steps"));
    // The local bound is max_steps plus the answer-turn margin.
    assert_eq!(sb.requests().len(), 4, "2 steps + margin of 2");
}

#[test]
fn the_pack_skill_loads_into_the_system_prompt() {
    let sb = Sandbox::new("skill", vec![msg("ok", 1)]);
    init_pack(&sb);
    let out = sb.run(&["run", "-p", "x", "--out", "report.json"]);
    assert!(out.status.success());
    let instructions = sb.requests()[0]["instructions"].as_str().unwrap().to_string();
    assert!(instructions.contains("Equalizer SWE task loop"), "{instructions}");
    assert!(instructions.contains("## Skill: equalizer-swe"), "{instructions}");
    // The pack's AGENTS.md rules ride along.
    assert!(instructions.contains("the Perplexity Agent API"), "{instructions}");
}

#[test]
fn without_the_pack_no_skill_is_loaded() {
    let sb = Sandbox::new("no-skill", vec![msg("ok", 1)]);
    let out = sb.run(&["run", "-p", "x"]);
    assert!(out.status.success());
    let instructions = sb.requests()[0]["instructions"].as_str().unwrap().to_string();
    assert!(instructions.contains("Never edit a test"), "the discipline always applies");
    assert!(!instructions.contains("## Skill:"), "{instructions}");
}

#[test]
fn an_explicit_skill_wins_over_the_default() {
    let sb = Sandbox::new("explicit-skill", vec![msg("ok", 1)]);
    init_pack(&sb);
    let out = sb.run(&["run", "-p", "x", "--skill", "equalizer-verify"]);
    assert!(out.status.success());
    let instructions = sb.requests()[0]["instructions"].as_str().unwrap().to_string();
    assert!(instructions.contains("## Skill: equalizer-verify"), "{instructions}");
    assert!(!instructions.contains("## Skill: equalizer-swe"), "{instructions}");
}

#[test]
fn a_saved_conversation_can_be_resumed_across_runs() {
    let sb = Sandbox::new(
        "resume-file",
        vec![
            call("bash", json!({"command": "echo hi > a.txt"}), "call_1", 1),
            msg("first run done", 2),
            msg("second run done", 3),
        ],
    );
    let out = sb.run(&["run", "-p", "create a.txt", "--test", "test -f a.txt", "--out", "one.json"]);
    assert!(out.status.success());
    let first = read_report(&sb.work.join("one.json"));
    let conversation = sb.work.join(first["conversation"].as_str().unwrap());
    assert!(conversation.is_file(), "conversation.json must exist: {}", conversation.display());
    let conversation = conversation.display().to_string();

    let out2 = sb.run(&[
        "run",
        "-p",
        "now continue",
        "--resume",
        &conversation,
        "--out",
        "two.json",
    ]);
    assert!(out2.status.success());
    // The resumed request starts from the stored conversation, not from zero.
    let input = sb.input_of(2);
    assert!(input.len() >= 4, "stored items plus the new message: {input:?}");
    let has_new = input
        .iter()
        .any(|i| i["type"] == "message" && i["content"] == "now continue");
    assert!(has_new, "the new prompt must be in the conversation: {input:?}");
    let has_prior = input
        .iter()
        .any(|i| i["type"] == "message" && i["content"][0]["text"] == "first run done");
    assert!(has_prior, "the prior answer must be replayed: {input:?}");
}

#[test]
fn resuming_an_unknown_run_is_a_usage_error() {
    let sb = Sandbox::new("resume-missing", vec![msg("ok", 1)]);
    let out = sb.run(&["run", "-p", "x", "--resume", "no-such-run"]);
    assert_eq!(out.status.code(), Some(2));
    let text = format!(
        "{}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(text.contains("cannot resume"), "{text}");
    assert!(sb.requests().is_empty());
}

#[test]
fn a_bad_timeout_is_rejected_before_anything_is_spent() {
    let sb = Sandbox::new("bad-timeout", vec![msg("ok", 1)]);
    let out = sb.run(&["run", "-p", "x", "--timeout", "1w"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(sb.requests().is_empty());
}

#[test]
fn the_events_file_is_written_as_ndjson() {
    let sb = Sandbox::new(
        "events",
        vec![
            call("bash", json!({"command": "true"}), "call_1", 1),
            msg("ok", 2),
        ],
    );
    let out = sb.run(&["run", "-p", "x", "--events", "events.ndjson"]);
    assert!(out.status.success());
    let text = fs::read_to_string(sb.work.join("events.ndjson")).unwrap();
    let events: Vec<Value> = text
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()
        .expect("every line is one JSON object");
    assert_eq!(events[0]["type"], "step");
    assert_eq!(events[0]["tool_calls"][0]["name"], "bash");
    assert_eq!(events.last().unwrap()["type"], "turn.usage");
}

#[test]
fn run_records_land_in_run_jsonl() {
    let sb = Sandbox::new("records", vec![msg("done", 1)]);
    let out = sb.run(&["run", "-p", "do it", "--test", "true"]);
    assert!(out.status.success());
    let text = fs::read_to_string(sb.work.join(".equalizer").join("run.jsonl")).unwrap();
    let lines: Vec<Value> = text
        .lines()
        .map(serde_json::from_str)
        .collect::<Result<_, _>>()
        .unwrap();
    assert!(lines.iter().any(|l| l["kind"] == "report"));
    assert!(lines.iter().any(|l| l["kind"] == "events"));
    let report = lines.iter().find(|l| l["kind"] == "report").unwrap();
    assert_eq!(report["verified"], true);
    assert!(report["conversation"].is_string());
    assert!(report["total_cost"].as_f64().unwrap() > 0.0);
}

#[test]
fn home_is_refused_before_anything_runs() {
    let sb = Sandbox::new("home", vec![msg("never", 1)]);
    let home = std::env::var("HOME").unwrap_or_else(|_| "/".into());
    let out = Command::new(env!("CARGO_BIN_EXE_equalizer"))
        .args(["run", "-p", "x", "--dir", &home])
        .env("EQUALIZER_API_URL", &sb.url)
        .env("EQUALIZER_API_KEY", "k")
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(2));
    assert!(sb.requests().is_empty());
}

#[test]
fn doctor_reports_the_pack_the_key_and_the_endpoint() {
    let sb = Sandbox::new("doctor-ok", vec![msg("ok", 1)]);
    init_pack(&sb);
    let out = sb.run(&["doctor"]);
    assert!(out.status.success(), "doctor must be ready: {}", String::from_utf8_lossy(&out.stdout));
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("pack      installed"), "{text}");
    assert!(text.contains("key       set"), "{text}");
    assert!(text.contains("endpoint  reachable"), "{text}");
    assert!(text.contains("ready to run"), "{text}");
}

#[test]
fn doctor_names_a_missing_key() {
    let sb = Sandbox::new("doctor-key", vec![msg("ok", 1)]);
    let out = sb.run_opt(&["doctor"], false);
    assert_eq!(out.status.code(), Some(3));
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("key       NOT SET"), "{text}");
    assert!(text.contains("perplexity.ai/account/api"), "{text}");
}

#[test]
fn init_installs_the_pack_and_says_where() {
    let sb = Sandbox::new("init", vec![msg("ok", 1)]);
    let out = sb.run(&["init"]);
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("skill    "), "{text}");
    assert!(text.contains("AGENTS.md"), "{text}");
    assert!(sb.work.join(".agents/skills/equalizer-swe/SKILL.md").is_file());
    assert!(sb.work.join(".agents/skills/equalizer-verify/SKILL.md").is_file());
    // The installed skills and rules are exactly the embedded pack's.
    let pack_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../pack");
    for name in ["equalizer-swe", "equalizer-verify"] {
        let installed = fs::read_to_string(
            sb.work.join(".agents/skills").join(name).join("SKILL.md"),
        )
        .unwrap();
        let packed =
            fs::read_to_string(pack_root.join("skills").join(name).join("SKILL.md")).unwrap();
        assert_eq!(installed, packed, "skill {name} must be byte-identical to the pack");
    }
}

#[test]
fn init_merges_into_an_existing_agents_file() {
    let sb = Sandbox::new("init-merge", vec![msg("ok", 1)]);
    fs::write(sb.work.join("AGENTS.md"), "# House rules\n\nBe kind.\n").unwrap();
    let out = sb.run(&["init"]);
    assert!(out.status.success());
    let text = fs::read_to_string(sb.work.join("AGENTS.md")).unwrap();
    assert!(text.contains("Be kind."), "human rules survive: {text}");
    assert!(text.contains("equalizer:begin"), "{text}");
    // A second init replaces the section and keeps the human rules.
    fs::write(sb.work.join("AGENTS.md"), "# House rules\n\nBe kind. Be bold.\n").unwrap();
    let out2 = sb.run(&["init", "--force"]);
    assert!(out2.status.success());
    let text2 = fs::read_to_string(sb.work.join("AGENTS.md")).unwrap();
    assert!(text2.contains("Be bold."));
    assert_eq!(text2.matches("equalizer:begin").count(), 1, "no duplicate sections");
}

#[test]
fn second_init_is_refused_until_forced() {
    let sb = Sandbox::new("init-twice", vec![msg("ok", 1)]);
    assert!(sb.run(&["init"]).status.success());
    let out = sb.run(&["init"]);
    assert_eq!(out.status.code(), Some(2));
    let forced = sb.run(&["init", "--force"]);
    assert!(forced.status.success());
}

#[test]
fn usage_and_version_do_not_touch_the_api() {
    let sb = Sandbox::new("usage", vec![msg("ok", 1)]);
    let out = sb.run(&["help"]);
    assert!(out.status.success());
    let version = sb.run(&["--version"]);
    assert!(version.status.success());
    assert!(String::from_utf8_lossy(&version.stdout).starts_with("equalizer "));
    assert!(sb.requests().is_empty(), "no run may leave");
}

#[test]
fn a_model_chain_is_sent_as_models() {
    let sb = Sandbox::new("chain", vec![msg("ok", 1)]);
    let out = sb.run(&[
        "run",
        "-p",
        "x",
        "--model",
        "openai/gpt-6.2-sol",
        "--model",
        "anthropic/claude-sonnet-5-6",
    ]);
    assert!(out.status.success());
    let body = sb.requests()[0].clone();
    assert!(body.get("model").is_none(), "a chain is not a model: {body}");
    assert_eq!(
        body["models"],
        serde_json::json!(["openai/gpt-6.2-sol", "anthropic/claude-sonnet-5-6"]),
        "{body}"
    );
}

#[test]
fn a_single_model_is_sent_as_model() {
    let sb = Sandbox::new("single", vec![msg("ok", 1)]);
    let out = sb.run(&["run", "-p", "x", "--model", "google/gemini-3.8-flash"]);
    assert!(out.status.success());
    let body = sb.requests()[0].clone();
    assert_eq!(body["model"], "google/gemini-3.8-flash");
    assert!(body.get("models").is_none());
    // The stable cache key rides along.
    assert!(body["prompt_cache_key"].is_string(), "{body}");
}

#[test]
fn the_cost_budget_stops_a_runaway() {
    // Step 1 is a tool call that reports a large cost; the budget is a
    // fraction of it, so the loop must stop before step 2.
    let expensive = call("bash", json!({"command": "true"}), "call_1", 1);
    let mut expensive = expensive;
    expensive["usage"]["cost"]["total_cost"] = json!(5.0);
    let sb = Sandbox::new(
        "cost",
        vec![expensive, call("bash", json!({"command": "true"}), "call_2", 2), msg("never", 3)],
    );
    let out = sb.run(&["run", "-p", "x", "--out", "report.json", "--max-cost", "0.01"]);
    assert_eq!(out.status.code(), Some(3));
    let report = read_report(&report_path(&sb));
    assert_eq!(report["stopped"], "CostBudget");
    assert!(report["remedy"].as_str().unwrap().contains("--max-cost"));
    assert_eq!(sb.requests().len(), 1, "no request may leave once the budget is hit");
}

#[test]
fn the_shell_state_persists_across_tool_calls() {
    let sb = Sandbox::new(
        "shell-state",
        vec![
            call("bash", json!({"command": "mkdir -p pkg && cd pkg && export NOTE=live"}), "call_1", 1),
            call("bash", json!({"command": "pwd; echo $NOTE"}), "call_2", 2),
            msg("done", 3),
        ],
    );
    let out = sb.run(&["run", "-p", "x", "--out", "report.json"]);
    assert!(out.status.success());
    // The second call's result must carry the first call's state.
    let input = sb.input_of(2);
    let second = input
        .iter()
        .find(|i| i["type"] == "function_call_output" && i["call_id"] == "call_2")
        .expect("the second call's output is replayed");
    let output = serde_json::from_str::<Value>(second["output"].as_str().unwrap()).unwrap();
    let text = output["output"].as_str().unwrap();
    assert!(text.contains("pkg"), "cwd persisted: {text}");
    assert!(text.contains("live"), "env persisted: {text}");
    assert!(output["cwd"].as_str().unwrap().contains("pkg"), "{output}");
}

#[test]
fn a_denylisted_command_is_declined_unless_yolo() {
    let sb = Sandbox::new(
        "denied",
        vec![
            call("bash", json!({"command": "sudo ls /"}), "call_1", 1),
            msg("adapted", 2),
        ],
    );
    let out = sb.run(&["run", "-p", "x", "--out", "report.json"]);
    assert!(out.status.success());
    let input = sb.input_of(1);
    let first = input
        .iter()
        .find(|i| i["type"] == "function_call_output" && i["call_id"] == "call_1")
        .expect("the declined result is replayed");
    let output = first["output"].as_str().unwrap();
    assert!(output.contains("declined"), "the model must see the refusal: {output}");
    assert!(output.contains("--yolo"), "the override is named: {output}");
}

#[test]
fn the_report_carries_the_diff_when_it_is_a_git_repo() {
    let sb = Sandbox::new(
        "diff",
        vec![
            call("bash", json!({"command": "echo hi > tracked.txt"}), "call_1", 1),
            msg("done", 2),
        ],
    );
    // Make the copy a git repo with one committed file.
    sb.run(&["bash", "-c", "true"]); // no-op, keeps the harness shape
    let git = |args: &[&str]| {
        Command::new("git")
            .args(args)
            .current_dir(&sb.work)
            .env("GIT_AUTHOR_NAME", "t")
            .env("GIT_AUTHOR_EMAIL", "t@t")
            .env("GIT_COMMITTER_NAME", "t")
            .env("GIT_COMMITTER_EMAIL", "t@t")
            .output()
            .unwrap()
    };
    let _ = git(&["init", "-q"]);
    let _ = git(&["add", "."]);
    let _ = git(&["commit", "-q", "-m", "base"]);
    let out = sb.run(&["run", "-p", "x", "--test", "true", "--out", "report.json"]);
    assert!(out.status.success());
    let report = read_report(&report_path(&sb));
    let diff = report["attempts"][0]["diff"].as_str().unwrap_or_default();
    assert!(diff.contains("tracked.txt"), "the diff names what changed: {diff}");
}

#[test]
fn chat_talks_and_answers_and_saves_the_conversation() {
    let sb = Sandbox::new("chat", vec![msg("hello back", 1), msg("second answer", 2)]);
    let mut out = Command::new(env!("CARGO_BIN_EXE_equalizer"))
        .args(["chat"])
        .current_dir(&sb.work)
        .env("EQUALIZER_API_URL", &sb.url)
        .env("EQUALIZER_API_KEY", "pplx-stub-key")
        .env_remove("PERPLEXITY_API_KEY")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = out.stdin.take().unwrap();
    let _ = stdin.write_all(b"say hello\nsay it again\n/exit\n");
    drop(stdin);
    let result = out.wait_with_output().unwrap();
    let text = String::from_utf8_lossy(&result.stdout);
    assert!(text.contains("hello back"), "{text}");
    assert!(text.contains("second answer"), "{text}");
    assert!(text.contains("resume with"), "{text}");
    // Both turns reached the API, and the conversation was saved per chat.
    assert_eq!(sb.requests().len(), 2);
    let chats = sb.work.join(".equalizer").join("chats");
    let stamps: Vec<_> = fs::read_dir(&chats)
        .expect("chats directory exists")
        .flatten()
        .collect();
    assert!(!stamps.is_empty(), "a chat stamp directory must exist");
    for stamp_dir in stamps {
        let path = stamp_dir.path().join("conversation.json");
        let text = fs::read_to_string(&path).unwrap();
        let conversation: Vec<Value> = serde_json::from_str(&text).unwrap();
        assert!(
            conversation.len() >= 4,
            "the saved conversation has both turns: {conversation:?}"
        );
    }
}
