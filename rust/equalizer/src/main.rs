//! Equalizer — Parasource's SWE harness.
//!
//! Equalizer uses the Perplexity CLI as its base: `perplexity computer exec`
//! runs the task, and Equalizer wraps it with what a software workflow needs —
//! a verification command, a bounded resume loop that feeds failures back into
//! the same session, structured run records, and a remedy for every way the CLI
//! can stop.
//!
//! ```text
//! equalizer run -p "make the failing test pass" --test "cargo test" --attempts 3
//! ```

mod pack;
mod perplexity;
mod pipeline;
mod session;

use pipeline::Settings;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

const USAGE: &str = "\
equalizer — Parasource's SWE harness (drives the Perplexity CLI)

USAGE
  equalizer init [--dir PATH] [--force]  install the Equalizer pack into a repo
  equalizer run [OPTIONS]                run a task, verify it, resume on failure
  equalizer exec [ARGS...]               pass through to `perplexity computer exec`
  equalizer doctor                       check the CLI, the plan, the pack
  equalizer help                         this text

THE PACK
  `init` writes the harness's own skills into `.agents/skills/` and standing
  rules into `AGENTS.md` — the extension points the Perplexity CLI reads natively.
  Every session the CLI starts in that folder then carries the Equalizer
  discipline. `run` loads the `equalizer-swe` skill into the session's first
  message automatically whenever the pack is installed.

RUN OPTIONS
  -p, --prompt <TEXT>       what to build or fix (required)
      --skill <NAME>        load this skill for the session's first message
                            (default: equalizer-swe, when the pack is installed)
      --test <CMD>          pass/fail command run after each attempt, e.g. \"cargo test\"
      --attempts <N>        runs in total when verification stays red (default 1)
      --model <ID>          model id, e.g. pplx_asi_deepseek_v4_1_flash_1214
      --effort <LEVEL>      reasoning effort the CLI accepts
      --timeout <DUR>       per-run limit handed to the CLI, e.g. 20m
      --resume <SESSION>    continue an existing session url or id
      --dir <PATH>          working copy to run in (default: here)
      --max-verify-output <N>  bytes of verification log to keep (default 4000)
      --interactive         stop and report when the session asks a question
      --json                print the whole report as one JSON object
      --events <PATH>       write the merged NDJSON event stream here
      --out <PATH>          write the report here

EXIT
  0  finished and verified (or finished, when no --test was given)
  1  finished but verification failed
  2  the CLI could not run, or bad usage
  3  the CLI stopped for its own reason (auth, plan, credits, timeout)

The CLI's own exit codes are interpreted for you: code 6 (Computer not on the
plan), 9 (credits), 5 (needs input), 124 (timeout) and the rest each produce a
named outcome and a remedy instead of a bare number.
";

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let code = match argv.first().map(String::as_str) {
        Some("run") => cmd_run(&argv[1..]),
        Some("init") => cmd_init(&argv[1..]),
        Some("exec") => cmd_exec(&argv[1..]),
        Some("doctor") => cmd_doctor(),
        Some("help") | Some("--help") | Some("-h") | None => {
            print!("{USAGE}");
            0
        }
        Some("--version") | Some("-V") => {
            println!("equalizer {}", env!("CARGO_PKG_VERSION"));
            0
        }
        Some(other) => {
            eprintln!("unknown command `{other}`\n");
            print!("{USAGE}");
            2
        }
    };
    std::process::exit(code);
}

struct Flags {
    prompt: Option<String>,
    skill: Option<String>,
    test: Option<String>,
    attempts: usize,
    model: Option<String>,
    effort: Option<String>,
    timeout: Option<String>,
    resume: Option<String>,
    dir: PathBuf,
    max_verify_output: usize,
    interactive: bool,
    json: bool,
    events: Option<PathBuf>,
    out: Option<PathBuf>,
}

fn parse_flags(args: &[String]) -> Result<Flags, String> {
    let mut f = Flags {
        prompt: None,
        skill: None,
        test: None,
        attempts: 1,
        model: None,
        effort: None,
        timeout: None,
        resume: None,
        dir: PathBuf::from("."),
        max_verify_output: 4000,
        interactive: false,
        json: false,
        events: None,
        out: None,
    };
    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let take = |i: &mut usize, name: &str| -> Result<String, String> {
            *i += 1;
            args.get(*i)
                .cloned()
                .ok_or_else(|| format!("{name} needs a value"))
        };
        match arg {
            "-p" | "--prompt" => f.prompt = Some(take(&mut i, arg)?),
            "--skill" => f.skill = Some(take(&mut i, arg)?),
            "--test" => f.test = Some(take(&mut i, arg)?),
            "--attempts" => {
                let v = take(&mut i, arg)?;
                f.attempts = v
                    .parse()
                    .map_err(|_| format!("--attempts wants a number, got `{v}`"))?;
            }
            "--model" => f.model = Some(take(&mut i, arg)?),
            "--effort" => f.effort = Some(take(&mut i, arg)?),
            "--timeout" => f.timeout = Some(take(&mut i, arg)?),
            "--resume" => f.resume = Some(take(&mut i, arg)?),
            "--dir" => f.dir = PathBuf::from(take(&mut i, arg)?),
            "--max-verify-output" => {
                let v = take(&mut i, arg)?;
                f.max_verify_output = v
                    .parse()
                    .map_err(|_| format!("--max-verify-output wants a number, got `{v}`"))?;
            }
            "--events" => f.events = Some(PathBuf::from(take(&mut i, arg)?)),
            "--out" => f.out = Some(PathBuf::from(take(&mut i, arg)?)),
            "--interactive" => f.interactive = true,
            "--json" => f.json = true,
            other => return Err(format!("unknown option `{other}`")),
        }
        i += 1;
    }
    Ok(f)
}

fn stamp() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    format!("{secs}")
}

fn in_home(dir: &Path) -> bool {
    let Ok(home) = std::env::var("HOME") else {
        return false;
    };
    let home = PathBuf::from(home);
    match (dir.canonicalize(), home.canonicalize()) {
        (Ok(d), Ok(h)) => d == h,
        _ => false,
    }
}

fn cmd_init(args: &[String]) -> i32 {
    let mut dir = PathBuf::from(".");
    let mut force = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--dir" => {
                i += 1;
                dir = args.get(i).cloned().map(PathBuf::from).unwrap_or_else(|| {
                    eprintln!("equalizer: --dir needs a value");
                    std::process::exit(2);
                });
            }
            "--force" => force = true,
            other => {
                eprintln!("equalizer: unknown option `{other}` for init");
                return 2;
            }
        }
        i += 1;
    }
    if !dir.is_dir() {
        eprintln!("equalizer: --dir {} is not a directory", dir.display());
        return 2;
    }
    match pack::install(&dir, force) {
        Ok(installed) => {
            println!("Equalizer pack installed in {}", dir.display());
            for skill in &installed.skills {
                println!("  skill    {}", skill.display());
            }
            let verb = if installed.agents_created { "created" } else { "merged into" };
            println!("  agents   {} {verb}", installed.agents.display());
            if !dir.join(".git").exists() {
                println!("  note     no .git here; sessions in this folder still read the pack");
            }
            println!();
            println!("The Perplexity CLI loads these natively: sessions started in");
            println!("this folder carry the skills, and `equalizer run` picks them up");
            println!("automatically on the session's first message.");
            0
        }
        Err(e) => {
            eprintln!("equalizer: {e}");
            2
        }
    }
}

fn cmd_run(args: &[String]) -> i32 {
    let flags = match parse_flags(args) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("equalizer: {e}");
            return 2;
        }
    };
    let Some(prompt) = flags.prompt.clone() else {
        eprintln!("equalizer: --prompt is required (see `equalizer help`)");
        return 2;
    };

    let workdir = flags.dir.clone();
    if !workdir.is_dir() {
        eprintln!("equalizer: --dir {} is not a directory", workdir.display());
        return 2;
    }
    // The CLI refuses to run in a home folder without --allow-home, and a SWE
    // run in $HOME is a mistake anyway: say so before spending anything.
    if in_home(&workdir) {
        eprintln!(
            "equalizer: refusing to run in your home folder.\n\
             Use --dir to point at a project."
        );
        return 2;
    }

    // Load the pack's task-loop skill on the first message when it is
    // installed. An explicit --skill wins; none when the pack is absent,
    // because the CLI would reject a skill that is not there.
    let skill = flags
        .skill
        .clone()
        .or_else(|| pack::has_pack(&workdir).then(|| pack::SKILL_SWE_NAME.to_string()));

    let settings = Settings {
        prompt: &prompt,
        test: flags.test.as_deref(),
        attempts: flags.attempts,
        model: flags.model.as_deref(),
        effort: flags.effort.as_deref(),
        timeout: flags.timeout.as_deref(),
        resume: flags.resume.as_deref(),
        interactive: flags.interactive,
        max_verify_output: flags.max_verify_output,
        skill,
    };

    let started = stamp();
    let outcome = match pipeline::run(&settings, &workdir, &started) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("equalizer: {e}");
            return 2;
        }
    };

    let report = &outcome.report;
    let mut record = session::Recorder::open(&workdir, &started);
    record.events(&outcome.events);
    record.report(report);

    if let Some(path) = &flags.events {
        let mut text = String::new();
        for event in &outcome.events {
            text.push_str(&event.to_string());
            text.push('\n');
        }
        if let Err(e) = std::fs::write(path, text) {
            eprintln!("equalizer: could not write --events: {e}");
        }
    }

    let json = serde_json::to_string_pretty(report).unwrap_or_default();
    if let Some(path) = &flags.out {
        if let Err(e) = std::fs::write(path, &json) {
            eprintln!("equalizer: could not write --out: {e}");
        }
    }

    if flags.json {
        println!("{json}");
    } else {
        print_human(report, &workdir, &outcome.workdir);
    }

    if report.success && (report.verified || report.test.is_none()) {
        if !report.verified {
            // Nothing was checked; do not let a green exit imply correctness.
            return if report.test.is_none() { 0 } else { 1 };
        }
        0
    } else if report.stopped == "Finished" {
        1
    } else {
        3
    }
}

fn print_human(report: &pipeline::Report, workdir: &Path, scratch: &Path) {
    println!();
    for attempt in &report.attempts {
        let mark = match &attempt.verification {
            Some(v) if v.passed => "PASS",
            Some(_) => "FAIL",
            None if attempt.ok => "DONE",
            None => "STOP",
        };
        println!(
            "  attempt {}/{}  {mark}  {:.1}s  {} events",
            attempt.index,
            report.attempts_used,
            attempt.seconds,
            attempt.event_count
        );
        if let Some(v) = &attempt.verification {
            if !v.passed {
                for line in v.output.lines().rev().take(6).collect::<Vec<_>>().iter().rev() {
                    println!("      | {line}");
                }
            }
        }
    }
    println!();
    if let Some(url) = &report.session_url {
        println!("  session   {url}");
    }
    println!("  state     {}", report.stopped);
    if report.verified {
        println!(
            "  verified  yes — `{}` passed",
            report.test.clone().unwrap_or_default()
        );
    } else if report.stopped != "Finished" {
        // The session never completed, so the command never got a chance.
        println!("  verified  no — the session stopped before verification ran");
    } else if report.test.is_some() {
        println!(
            "  verified  no — `{}` never passed",
            report.test.clone().unwrap_or_default()
        );
    } else {
        println!("  verified  no verification command was given");
    }
    if report.total_credits > 0.0 {
        println!("  credits   {:.3}", report.total_credits);
    }
    println!(
        "  records   {}",
        workdir.join(".equalizer").join("run.jsonl").display()
    );
    println!("  scratch   {}", scratch.display());
    println!();
    if !report.success {
        println!("  {}\n", report.remedy);
    }
}

fn cmd_exec(args: &[String]) -> i32 {
    match Command::new("perplexity")
        .arg("computer")
        .arg("exec")
        .args(args)
        .status()
    {
        Ok(status) => status.code().unwrap_or(2),
        Err(e) => {
            eprintln!("equalizer: cannot run `perplexity`: {e}");
            2
        }
    }
}

fn cmd_doctor() -> i32 {
    println!("equalizer doctor\n");

    // The pack is what makes a folder Equalizer-native, and checking it is
    // free and local — so it comes first, before anything that can stop the
    // report early.
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if pack::has_pack(&cwd) {
        println!("  pack       installed — 2 skills in .agents/skills/");
    } else {
        println!("  pack       not installed in this folder");
        println!("              run `equalizer init` to give sessions the task-loop skills");
    }

    let version = Command::new("perplexity").arg("--version").output();
    match &version {
        Ok(out) if out.status.success() => {
            let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
            println!("  cli        ok  {text}");
        }
        Ok(out) => {
            let text = String::from_utf8_lossy(&out.stderr).trim().to_string();
            println!("  cli        present but failing: {text}");
        }
        Err(e) => {
            println!("  cli        MISSING ({e})");
            println!("\n  install it, then try again: https://github.com/perplexityai/perplexity\n");
            return 2;
        }
    }

    // `computer status` is the authoritative answer on whether runs can start.
    match Command::new("perplexity")
        .args(["computer", "status"])
        .output()
    {
        Ok(out) => {
            let text = format!(
                "{}{}",
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr)
            );
            let text = text.trim();
            if text.to_lowercase().contains("not available") || text.to_lowercase().contains("paid") {
                println!("  computer   NOT ENABLED");
                for line in text.lines() {
                    println!("             {}", line.trim());
                }
                println!(
                    "\n  Equalizer drives `perplexity computer exec`, so it needs the same\n  \
                     access the CLI does. This account has none."
                );
                return 3;
            }
            println!("  computer   enabled");
            for line in text.lines().take(6) {
                println!("             {}", line.trim());
            }
        }
        Err(e) => println!("  computer   unknown ({e})"),
    }
    0
}
