//! Equaliser — a software-engineering agent.

mod agent;
mod model;
mod prompt;
mod session;
mod tools;

use agent::Agent;
use model::{Model, MockModel, OpenAiModel};
use session::Session;
use std::io::{BufRead, IsTerminal, Read, Write};
use std::path::PathBuf;
use tools::Policy;

const VERSION: &str = env!("CARGO_PKG_VERSION");

fn usage() -> String {
    format!(
        "equaliser {VERSION} — a software-engineering agent

USAGE
  equaliser                      start an interactive session in this repo
  equaliser -p \"fix the bug\"      run one task and exit
  echo \"task\" | equaliser         read the task from stdin

MODEL
  -m, --model <NAME>        model id (or EQUALISER_MODEL)
      --endpoint <URL>      OpenAI-compatible chat completions URL
      --api-key-file <P>    read the credential from a file
      --api-key-env <VAR>   environment variable holding it (EQUALISER_API_KEY)
      --mock <SCRIPT.json>  replay a scripted trajectory (offline testing)

AGENT
      --mode <plan|auto|yolo>  plan: read-only; auto: edits; yolo: edits+shell
      --allow-bash             permit shell in auto mode
      --max-steps <N>          step budget (default 30)
      --cwd <DIR>              workspace root (default: current directory)
      --session <PATH>         transcript path (default: .equaliser/session-*.jsonl)
  -v, --verbose                echo every model turn and observation
  -h, --help                   this text
  -V, --version                version"
    )
}

struct Args {
    prompt: Option<String>,
    model: Option<String>,
    endpoint: Option<String>,
    api_key_file: Option<String>,
    api_key_env: String,
    mock: Option<String>,
    mode: String,
    allow_bash: bool,
    max_steps: usize,
    cwd: PathBuf,
    session: Option<String>,
    verbose: bool,
}

fn parse_args() -> Result<Args, String> {
    let mut args = Args {
        prompt: None,
        model: std::env::var("EQUALISER_MODEL").ok(),
        endpoint: None,
        api_key_file: None,
        api_key_env: "EQUALISER_API_KEY".to_string(),
        mock: None,
        mode: "auto".to_string(),
        allow_bash: false,
        max_steps: 30,
        cwd: std::env::current_dir().map_err(|e| format!("cannot read cwd: {e}"))?,
        session: None,
        verbose: false,
    };
    let mut positional: Vec<String> = Vec::new();
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        let mut take = |name: &str| -> Result<String, String> {
            it.next().ok_or_else(|| format!("{name} needs a value"))
        };
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{}", usage());
                std::process::exit(0);
            }
            "-V" | "--version" => {
                println!("equaliser {VERSION}");
                std::process::exit(0);
            }
            "-v" | "--verbose" => args.verbose = true,
            "--allow-bash" => args.allow_bash = true,
            "-p" | "--print" => args.prompt = Some(take("--print")?),
            "-m" | "--model" => args.model = Some(take("--model")?),
            "--endpoint" => args.endpoint = Some(take("--endpoint")?),
            "--api-key-file" => args.api_key_file = Some(take("--api-key-file")?),
            "--api-key-env" => args.api_key_env = take("--api-key-env")?,
            "--mock" => args.mock = Some(take("--mock")?),
            "--mode" => args.mode = take("--mode")?,
            "--max-steps" => {
                args.max_steps = take("--max-steps")?
                    .parse()
                    .map_err(|_| "--max-steps must be a number".to_string())?
            }
            "--cwd" => args.cwd = PathBuf::from(take("--cwd")?),
            "--session" => args.session = Some(take("--session")?),
            other if other.starts_with('-') => {
                return Err(format!("unknown flag {other}\n\n{}", usage()))
            }
            other => positional.push(other.to_string()),
        }
    }
    if args.prompt.is_none() && !positional.is_empty() {
        args.prompt = Some(positional.join(" "));
    }
    if !["plan", "auto", "yolo"].contains(&args.mode.as_str()) {
        return Err(format!("--mode must be plan, auto or yolo (got {})", args.mode));
    }
    Ok(args)
}

fn build_model(args: &Args) -> Result<Box<dyn Model>, String> {
    if let Some(script) = &args.mock {
        return Ok(Box::new(MockModel::from_file(script).map_err(|e| e.0)?));
    }
    let model = args
        .model
        .clone()
        .ok_or_else(|| "no model: pass --model <name> or set EQUALISER_MODEL".to_string())?;
    let client = OpenAiModel::new(
        &model,
        args.endpoint.as_deref(),
        args.api_key_file.as_deref(),
        &args.api_key_env,
    )
    .map_err(|e| e.0)?;
    Ok(Box::new(client))
}

fn run_one(args: &Args, task: &str) -> i32 {
    let cwd = match args.cwd.canonicalize() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("equaliser: cannot use {}: {e}", args.cwd.display());
            return 2;
        }
    };
    let mut model = match build_model(args) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("equaliser: {e}");
            return 2;
        }
    };
    let model_name = model.name().to_string();
    let session = Session::new(args.session.as_deref(), &cwd);
    let policy = Policy::for_mode(&args.mode, args.allow_bash);
    let mut agent = Agent {
        model: model.as_mut(),
        cwd: &cwd,
        mode: args.mode.clone(),
        policy,
        max_steps: args.max_steps,
        session: Some(&session),
        verbose: args.verbose,
    };
    match agent.run(task) {
        Ok(outcome) => {
            println!("{}", outcome.summary);
            println!(
                "\n[{} · {} step(s), {} blocked, session {}]",
                model_name,
                outcome.steps,
                outcome.calls_blocked,
                session.path().display()
            );
            if outcome.finished {
                0
            } else {
                1
            }
        }
        Err(e) => {
            eprintln!("equaliser: {e}");
            1
        }
    }
}

fn main() {
    let args = match parse_args() {
        Ok(a) => a,
        Err(e) => {
            eprintln!("equaliser: {e}");
            std::process::exit(2);
        }
    };

    if let Some(task) = args.prompt.clone() {
        std::process::exit(run_one(&args, &task));
    }

    let stdin = std::io::stdin();
    if !stdin.is_terminal() {
        let mut buffer = String::new();
        if stdin.lock().read_to_string(&mut buffer).is_ok() && !buffer.trim().is_empty() {
            std::process::exit(run_one(&args, buffer.trim()));
        }
        eprintln!("equaliser: no task on stdin");
        std::process::exit(2);
    }

    println!("equaliser {VERSION} — {} (mode {})", args.cwd.display(), args.mode);
    println!("type a task, or `exit`. Ctrl-C to abort.\n");
    loop {
        print!("equaliser> ");
        let _ = std::io::stdout().flush();
        let mut line = String::new();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }
        let task = line.trim();
        if task.is_empty() {
            continue;
        }
        if task == "exit" || task == "quit" {
            break;
        }
        run_one(&args, task);
        println!();
    }
}
