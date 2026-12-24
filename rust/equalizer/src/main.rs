//! Equalizer — Parasource's SWE harness.
//!
//! Equalizer drives the Perplexity Agent API directly: pay-as-you-go, no
//! subscription, tools the harness executes itself in the working copy. What
//! the harness adds on top of a bare API call is what a software workflow
//! needs — a declared tool set, a verification command, a bounded resume loop
//! that feeds failures back into the same conversation, structured run
//! records, and a remedy for every way the API can stop.
//!
//! ```text
//! equalizer run -p "make the failing test pass" --test "cargo test" --attempts 3
//! ```

mod agent;
mod pack;
mod pipeline;
mod prompt;
mod session;
mod tools;

use pipeline::Settings;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const USAGE: &str = "\
equalizer — Parasource's SWE harness (drives the Perplexity Agent API)

USAGE
  equalizer init [--dir PATH] [--force]  install the Equalizer pack into a repo
  equalizer run [OPTIONS]                run a task, verify it, resume on failure
  equalizer doctor                       check the pack, the API key, the endpoint
  equalizer help                         this text

THE ENGINE
  Pay-as-you-go API, no subscription: set PERPLEXITY_API_KEY from
  perplexity.ai/account/api and Equalizer never needs a paid plan. Each run
  calls POST /v1/agent with the repository's rules and skills composed into
  the system prompt, and executes the model's tool calls (bash, read_file,
  write_file, edit_file) locally in the working copy.

THE PACK
  `init` writes the harness's own skills into `.agents/skills/` and standing
  rules into `AGENTS.md`. `run` loads the `equalizer-swe` skill into the system
  prompt automatically whenever the pack is installed.

RUN OPTIONS
  -p, --prompt <TEXT>       what to build or fix (required)
      --skill <NAME>        load this skill into the system prompt; repeatable
                            (default: equalizer-swe, when the pack is installed)
      --test <CMD>          pass/fail command run after each attempt, e.g. \"cargo test\"
      --attempts <N>        runs in total when verification stays red (default 1)
      --model <ID>          Agent API model id, e.g. openai/gpt-6.2-sol (the default)
      --effort <LEVEL>      a tuned model bundle instead of a bare model
      --max-steps <N>       bound on tool-calling rounds per attempt (default 40)
      --timeout <DUR>       per-attempt wall clock, e.g. 20m
      --resume <RUN>        continue a previous run: its stamp, or a path to
                            its .equalizer/runs/<stamp>/conversation.json
      --dir <PATH>          working copy to run in (default: here)
      --max-verify-output <N>  characters of verification log to keep (default 4000)
      --json                print the whole report as one JSON object
      --events <PATH>       write the merged NDJSON event stream here
      --out <PATH>          write the report here

EXIT
  0  finished and verified (or finished, when no --test was given)
  1  finished but verification failed
  2  bad usage
  3  the API stopped for its own reason: no key, no credit, rate limit,
     unreachable, timeout — each with a named remedy in the report
";

fn main() {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let code = match argv.first().map(String::as_str) {
        Some("run") => cmd_run(&argv[1..]),
        Some("init") => cmd_init(&argv[1..]),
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
    skills: Vec<String>,
    test: Option<String>,
    attempts: usize,
    model: Option<String>,
    effort: Option<String>,
    max_steps: usize,
    timeout: Option<String>,
    resume: Option<String>,
    dir: PathBuf,
    max_verify_output: usize,
    json: bool,
    events: Option<PathBuf>,
    out: Option<PathBuf>,
}

fn parse_flags(args: &[String]) -> Result<Flags, String> {
    let mut f = Flags {
        prompt: None,
        skills: Vec::new(),
        test: None,
        attempts: 1,
        model: None,
        effort: None,
        max_steps: 40,
        timeout: None,
        resume: None,
        dir: PathBuf::from("."),
        max_verify_output: 4000,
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
            "--skill" => f.skills.push(take(&mut i, arg)?),
            "--test" => f.test = Some(take(&mut i, arg)?),
            "--attempts" => {
                let v = take(&mut i, arg)?;
                f.attempts = v
                    .parse()
                    .map_err(|_| format!("--attempts wants a number, got `{v}`"))?;
            }
            "--model" => f.model = Some(take(&mut i, arg)?),
            "--effort" => f.effort = Some(take(&mut i, arg)?),
            "--max-steps" => {
                let v = take(&mut i, arg)?;
                f.max_steps = v
                    .parse()
                    .map_err(|_| format!("--max-steps wants a number, got `{v}`"))?;
            }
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
            println!("`equalizer run` in this folder loads the skills into the system");
            println!("prompt automatically; the rules in AGENTS.md apply to every run.");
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
    // A SWE run in $HOME is a mistake: say so before spending anything.
    if in_home(&workdir) {
        eprintln!(
            "equalizer: refusing to run in your home folder.\n\
             Use --dir to point at a project."
        );
        return 2;
    }

    // The pack's task-loop skill loads by default when installed; an explicit
    // --skill wins; without the pack, none — an invented skill name would
    // only add a "not found" note to the prompt.
    let skills = if flags.skills.is_empty() {
        prompt::default_skills(&workdir)
    } else {
        flags.skills.clone()
    };

    let settings = Settings {
        prompt: &prompt,
        test: flags.test.as_deref(),
        attempts: flags.attempts,
        model: flags.model.as_deref(),
        effort: flags.effort.as_deref(),
        max_steps: flags.max_steps,
        timeout: flags.timeout.as_deref(),
        resume: flags.resume.as_deref(),
        skills,
        max_verify_output: flags.max_verify_output,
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

    if report.success {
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
            "  attempt {}/{}  {mark}  {:.1}s  {} steps, {} tool calls",
            attempt.index,
            report.attempts_used,
            attempt.seconds,
            attempt.steps,
            attempt.tool_calls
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
    println!("  run       {}", report.run);
    if let Some(conversation) = &report.conversation {
        println!("  conversation {conversation}");
    }
    println!("  state     {}", report.stopped);
    if report.verified {
        println!(
            "  verified  yes — `{}` passed",
            report.test.clone().unwrap_or_default()
        );
    } else if report.stopped != "Finished" {
        println!("  verified  no — the run stopped before verification ran");
    } else if report.test.is_some() {
        println!(
            "  verified  no — `{}` never passed",
            report.test.clone().unwrap_or_default()
        );
    } else {
        println!("  verified  no verification command was given");
    }
    if report.total_cost > 0.0 {
        println!(
            "  cost      ${:.4}  ({} in / {} out tokens)",
            report.total_cost, report.total_input_tokens, report.total_output_tokens
        );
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

/// The API origin, for the doctor's free reachability probe.
fn api_origin() -> String {
    let endpoint = agent::endpoint();
    match endpoint.split_once("://") {
        Some((_, rest)) => format!(
            "{}://{}",
            endpoint.split("://").next().unwrap_or("https"),
            rest.split('/').next().unwrap_or("api.perplexity.ai")
        ),
        None => "https://api.perplexity.ai".to_string(),
    }
}

fn cmd_doctor() -> i32 {
    println!("equalizer doctor\n");

    // The pack is what makes a folder Equalizer-native, and checking it is
    // free and local — so it comes first, before anything that can stop the
    // report early.
    let cwd = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    if pack::has_pack(&cwd) {
        println!("  pack      installed — 2 skills in .agents/skills/");
    } else {
        println!("  pack      not installed in this folder");
        println!("             run `equalizer init` to give runs the task-loop skills");
    }

    let mut ready = true;

    // The key is never printed, only named.
    match agent::api_key() {
        Some(_) => println!("  key       set ({}PERPLEXITY_API_KEY)",
            if std::env::var("EQUALIZER_API_KEY").map(|k| !k.trim().is_empty()).unwrap_or(false) { "EQUALIZER_API_KEY; " } else { "" }),
        None => {
            ready = false;
            println!("  key       NOT SET");
            println!("             generate one at perplexity.ai/account/api, then:");
            println!("             export PERPLEXITY_API_KEY=pplx-…");
        }
    }

    let origin = api_origin();
    let agent = ureq::AgentBuilder::new()
        .timeout(std::time::Duration::from_secs(10))
        .build();
    match agent.get(&origin).call() {
        Ok(_) => println!("  endpoint  reachable  {origin}"),
        Err(ureq::Error::Status(_, _)) => println!("  endpoint  reachable  {origin}"),
        Err(e) => {
            ready = false;
            println!("  endpoint  UNREACHABLE  {origin}");
            println!("             {e}");
        }
    }

    println!("  model     default {}", agent::DEFAULT_MODEL);
    println!();
    if ready {
        println!("  ready to run. Pay-as-you-go: no subscription is required.");
        0
    } else {
        println!("  fix the lines above, then run `equalizer doctor` again.");
        3
    }
}
