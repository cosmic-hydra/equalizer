//! End-to-end tests for the harness.
//!
//! A real `perplexity computer exec` needs a paid plan, so these tests put a
//! **stub** named `perplexity` first on PATH. The stub speaks the documented
//! surface — NDJSON events on stdout, `--output-last-message` for the answer,
//! documented exit codes — which is exactly the contract the driver codes
//! against. That makes the loop testable in CI without spending anything, and
//! it pins the contract: if the CLI changes shape, the driver breaks here first.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::atomic::{AtomicU32, Ordering};

static COUNTER: AtomicU32 = AtomicU32::new(0);

struct Sandbox {
    root: PathBuf,
}

impl Sandbox {
    fn new(tag: &str) -> Sandbox {
        let n = COUNTER.fetch_add(1, Ordering::SeqCst);
        let root = std::env::temp_dir().join(format!(
            "equalizer-it-{}-{tag}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(root.join("bin")).unwrap();
        fs::create_dir_all(root.join("work")).unwrap();
        let sb = Sandbox { root };
        sb.write_stub();
        sb
    }

    fn bin(&self) -> PathBuf {
        self.root.join("bin")
    }
    fn work(&self) -> PathBuf {
        self.root.join("work")
    }
    fn stub_log(&self) -> PathBuf {
        self.root.join("stub-args.log")
    }

    /// A stand-in for the Perplexity CLI.
    fn write_stub(&self) {
        let script = r#"#!/bin/sh
# Stub Perplexity CLI: emits the documented NDJSON events and honours
# --output-last-message, then exits with $STUB_EXIT (default 0).
out=""
prev=""
for a in "$@"; do
  if [ "$prev" = "--output-last-message" ]; then out="$a"; fi
  prev="$a"
done
printf '%s\n' "$*" >> "$STUB_LOG"
print_event() { printf '%s\n' "$1"; }
print_event '{"type":"session.started","thread_id":"th_1","web_url":"https://example.test/tasks/th_1"}'
print_event '{"type":"status","detail":"working"}'
print_event '{"type":"turn.usage","credits":0.25}'
if [ -n "$out" ]; then printf 'stub answer\n' > "$out"; fi
code="${STUB_EXIT:-0}"
if [ "$code" != "0" ]; then
  echo "Error: stub refused with code $code" >&2
fi
exit "$code"
"#;
        let path = self.bin().join("perplexity");
        fs::write(&path, script).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
        }
    }

    /// Each invocation starts with the `computer exec` subcommand. A resumed
    /// prompt contains newlines, so counting raw lines overcounts.
    fn invocations(&self) -> Vec<String> {
        let text = fs::read_to_string(self.stub_log()).unwrap_or_default();
        text.lines()
            .filter(|l| l.starts_with("computer exec"))
            .map(str::to_string)
            .collect()
    }

    fn run(&self, args: &[&str]) -> Output {
        let path_var = format!(
            "{}:{}",
            self.bin().display(),
            std::env::var("PATH").unwrap_or_default()
        );
        let out = Command::new(env!("CARGO_BIN_EXE_equalizer"))
            .args(args)
            .current_dir(self.work())
            .env("PATH", path_var)
            .env("STUB_LOG", self.stub_log())
            .env("STUB_EXIT", "0")
            .output()
            .expect("run equalizer");
        Output {
            code: out.status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&out.stdout).to_string(),
            stderr: String::from_utf8_lossy(&out.stderr).to_string(),
        }
    }

    fn run_with_exit(&self, args: &[&str], exit: &str) -> Output {
        let path_var = format!(
            "{}:{}",
            self.bin().display(),
            std::env::var("PATH").unwrap_or_default()
        );
        let out = Command::new(env!("CARGO_BIN_EXE_equalizer"))
            .args(args)
            .current_dir(self.work())
            .env("PATH", path_var)
            .env("STUB_LOG", self.stub_log())
            .env("STUB_EXIT", exit)
            .output()
            .expect("run equalizer");
        Output {
            code: out.status.code().unwrap_or(-1),
            stdout: String::from_utf8_lossy(&out.stdout).to_string(),
            stderr: String::from_utf8_lossy(&out.stderr).to_string(),
        }
    }
}

impl Drop for Sandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

struct Output {
    code: i32,
    stdout: String,
    stderr: String,
}

fn read_report(path: &Path) -> serde_json::Value {
    let text = fs::read_to_string(path).expect("report file written by --out");
    serde_json::from_str(&text).expect("report is json")
}

#[test]
fn runs_a_task_and_records_the_session() {
    let sb = Sandbox::new("happy");
    let out = sb.run(&["run", "-p", "add a docstring", "--json"]);
    assert_eq!(out.code, 0, "stdout={} stderr={}", out.stdout, out.stderr);

    let report: serde_json::Value = serde_json::from_str(&out.stdout).expect("json report");
    assert_eq!(report["success"], true);
    assert_eq!(report["verified"], false, "no --test means nothing was verified");
    assert_eq!(
        report["session_url"], "https://example.test/tasks/th_1",
        "session url must be lifted out of the NDJSON"
    );
    assert!((report["total_credits"].as_f64().unwrap() - 0.25).abs() < 1e-9);

    // The run log is the audit trail.
    let log = sb.work().join(".equalizer/run.jsonl");
    let text = fs::read_to_string(&log).expect("run.jsonl");
    assert!(text.contains("\"kind\":\"report\""), "{text}");
    assert!(text.contains("th_1"), "{text}");
}

#[test]
fn passes_when_the_verification_command_passes() {
    let sb = Sandbox::new("green");
    let report_path = sb.root.join("report.json");
    let out = sb.run(&[
        "run",
        "-p",
        "fix the build",
        "--test",
        "true",
        "--out",
        report_path.to_str().unwrap(),
    ]);
    assert_eq!(out.code, 0, "{} {}", out.stdout, out.stderr);
    let report = read_report(&report_path);
    assert_eq!(report["verified"], true);
    assert_eq!(report["attempts_used"], 1);
}

#[test]
fn resumes_the_same_session_with_the_failure_until_it_passes() {
    let sb = Sandbox::new("loop");
    // Fails on the first call, passes on the second.
    let check = sb.work().join("check.sh");
    fs::write(
        &check,
        "#!/bin/sh\n\
         if [ -f \"$PWD/.passed\" ]; then exit 0; fi\n\
         touch \"$PWD/.passed\"\n\
         echo 'error[E0308]: mismatched types in src/main.rs' >&2\n\
         exit 1\n",
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(&check, fs::Permissions::from_mode(0o755)).unwrap();
    }

    let report_path = sb.root.join("loop-report.json");
    let out = sb.run(&[
        "run",
        "-p",
        "make it compile",
        "--test",
        "./check.sh",
        "--attempts",
        "3",
        "--out",
        report_path.to_str().unwrap(),
    ]);
    assert_eq!(out.code, 0, "stdout={} stderr={}", out.stdout, out.stderr);

    let report = read_report(&report_path);
    assert_eq!(report["attempts_used"], 2, "one red run, then one green run");
    assert_eq!(report["verified"], true);
    let attempts = report["attempts"].as_array().unwrap();
    assert_eq!(attempts[0]["verification"]["passed"], false);
    assert_eq!(attempts[1]["verification"]["passed"], true);

    // The second run must be a resume of the first session, and must carry the
    // compiler error as its prompt rather than the original one.
    let lines = sb.invocations();
    assert_eq!(lines.len(), 2, "expected exactly two CLI invocations:\n{lines:?}");
    assert!(
        !lines[0].contains("--resume"),
        "first run starts a session: {}",
        lines[0]
    );
    assert!(
        lines[1].contains("--resume https://example.test/tasks/th_1"),
        "second run must continue the session: {}",
        lines[1]
    );
    // The feedback prompt is multi-line, so it continues past the invocation's
    // first physical line: check the whole log.
    let whole_log = fs::read_to_string(sb.stub_log()).unwrap();
    assert!(
        whole_log.contains("mismatched types"),
        "the failure text must reach the model:\n{whole_log}"
    );
    assert!(
        whole_log.contains("The verification command failed (exit 1)"),
        "the resume must explain what went wrong:\n{whole_log}"
    );
    assert!(
        lines[0].contains("--on-interaction deny") && lines[1].contains("--on-interaction deny"),
        "headless runs must not block on approvals"
    );
}

#[test]
fn gives_up_after_the_attempt_budget_and_reports_why() {
    let sb = Sandbox::new("exhausted");
    let report_path = sb.root.join("red-report.json");
    let out = sb.run(&[
        "run",
        "-p",
        "impossible",
        "--test",
        "echo still broken >&2; exit 1",
        "--attempts",
        "2",
        "--out",
        report_path.to_str().unwrap(),
    ]);
    assert_eq!(out.code, 1, "verification failed, so the harness must not claim success");
    let report = read_report(&report_path);
    assert_eq!(report["success"], false);
    assert_eq!(report["verified"], false);
    assert_eq!(report["attempts_used"], 2);
    assert_eq!(sb.invocations().len(), 2, "must stop at --attempts");
}

#[test]
fn plan_gated_account_stops_immediately_with_a_remedy() {
    let sb = Sandbox::new("no-plan");
    // Exit 6 is the documented "not enabled for this account".
    let out = sb.run_with_exit(&["run", "-p", "anything", "--attempts", "5", "--json"], "6");
    assert_eq!(out.code, 3, "a CLI-side stop is its own exit class");

    let report: serde_json::Value = serde_json::from_str(&out.stdout).expect("json report");
    assert_eq!(report["stopped"], "NotEnabled");
    assert_eq!(report["success"], false);
    let remedy = report["remedy"].as_str().unwrap();
    assert!(remedy.contains("paid"), "{remedy}");

    // Retrying a plan problem burns nothing but time, so it must not retry.
    assert_eq!(sb.invocations().len(), 1, "must not retry a non-retryable stop");
}

#[test]
fn credit_exhaustion_is_not_retried_either() {
    let sb = Sandbox::new("credits");
    let out = sb.run_with_exit(&["run", "-p", "big job", "--json"], "9");
    assert_eq!(out.code, 3);
    let report: serde_json::Value = serde_json::from_str(&out.stdout).unwrap();
    assert_eq!(report["stopped"], "OutOfCredits");
    assert_eq!(sb.invocations().len(), 1);
}

#[test]
fn refuses_to_run_in_the_home_folder() {
    let sb = Sandbox::new("home");
    let home = std::env::var("HOME").unwrap();
    let out = sb.run(&["run", "-p", "x", "--dir", &home]);
    assert_eq!(out.code, 2, "must refuse before spending anything");
    assert!(
        out.stderr.contains("home folder"),
        "stderr={}",
        out.stderr
    );
    assert!(!sb.stub_log().exists(), "the CLI must never be invoked");
}

#[test]
fn flags_are_forwarded_to_the_cli() {
    let sb = Sandbox::new("flags");
    let out = sb.run(&[
        "run",
        "-p",
        "do the thing",
        "--model",
        "deepseek/deepseek-v4.1-flash-1214",
        "--effort",
        "high",
        "--timeout",
        "20m",
    ]);
    assert_eq!(out.code, 0, "{}", out.stderr);
    let joined = sb.invocations().join("\n");
    let log = joined.as_str();
    assert!(log.contains("--model deepseek/deepseek-v4.1-flash-1214"), "{log}");
    assert!(log.contains("--effort high"), "{log}");
    assert!(log.contains("--timeout 20m"), "{log}");
    assert!(log.contains("do the thing"), "{log}");
}

#[test]
fn events_file_is_rewritten_as_plain_ndjson() {
    let sb = Sandbox::new("events");
    let events_path = sb.root.join("merged.ndjson");
    let out = sb.run(&[
        "run",
        "-p",
        "collect events",
        "--events",
        events_path.to_str().unwrap(),
    ]);
    assert_eq!(out.code, 0, "{}", out.stderr);
    let text = fs::read_to_string(&events_path).unwrap();
    let count = text.lines().filter(|l| !l.trim().is_empty()).count();
    assert_eq!(count, 3, "all three stub events survive:\n{text}");
    for line in text.lines() {
        serde_json::from_str::<serde_json::Value>(line).expect("each line is json");
    }
}

#[test]
fn doctor_explains_an_account_without_computer_access() {
    let sb = Sandbox::new("doctor");
    // A stub whose `computer status` reports the plan gate.
    fs::write(
        sb.bin().join("perplexity"),
        "#!/bin/sh\n\
         case \"$1\" in\n\
           --version) echo '2026.12.23.1797984783+5211dfa'; exit 0 ;;\n\
           computer) echo 'Computer access: not available — requires a paid plan'; exit 0 ;;\n\
         esac\n\
         exit 0\n",
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(sb.bin().join("perplexity"), fs::Permissions::from_mode(0o755)).unwrap();
    }
    let out = sb.run(&["doctor"]);
    assert_eq!(out.code, 3, "doctor must fail loudly when runs cannot start");
    assert!(out.stdout.contains("NOT ENABLED"), "{}", out.stdout);
    assert!(out.stdout.contains("paid"), "{}", out.stdout);
}

#[test]
fn usage_and_version_do_not_touch_the_cli() {
    let sb = Sandbox::new("meta");
    assert_eq!(sb.run(&["help"]).code, 0);
    assert_eq!(sb.run(&["--version"]).code, 0);
    assert_eq!(sb.run(&["nonsense"]).code, 2);
    assert!(!sb.stub_log().exists());
}
