//! Equaliser compute core.
//!
//! `run` takes a JSON array of jobs and writes a JSON array of results, running
//! them in parallel across cores. Everything else here exists to test or time it.

mod calib;
mod contam;
mod mt;
mod norm;
mod protocol;
mod stats;

use rayon::prelude::*;
use std::io::Write;
use std::time::Instant;

fn read_jobs(path: &str) -> Result<Vec<protocol::Job>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    serde_json::from_str(&text).map_err(|e| format!("invalid jobs json: {e}"))
}

fn cmd_run(args: &[String]) -> i32 {
    let jobs_path = match args.first() {
        Some(p) => p,
        None => {
            eprintln!("usage: equaliser-core run <jobs.json> [out.json]");
            return 2;
        }
    };
    let jobs = match read_jobs(jobs_path) {
        Ok(j) => j,
        Err(e) => {
            eprintln!("{e}");
            return 2;
        }
    };
    let results: Vec<protocol::Outcome> = jobs.par_iter().map(protocol::run_job).collect();
    let text = match serde_json::to_string(&results) {
        Ok(t) => t,
        Err(e) => {
            eprintln!("cannot serialise results: {e}");
            return 2;
        }
    };
    match args.get(1) {
        Some(out) => {
            if let Err(e) = std::fs::write(out, text) {
                eprintln!("cannot write {out}: {e}");
                return 2;
            }
        }
        None => {
            let stdout = std::io::stdout();
            let mut lock = stdout.lock();
            let _ = lock.write_all(text.as_bytes());
            let _ = lock.write_all(b"\n");
        }
    }
    0
}

fn cmd_mt(args: &[String]) -> i32 {
    let seed: i64 = args.first().and_then(|s| s.parse().ok()).unwrap_or(0);
    let count: usize = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(10);
    let modulo: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(1000);
    let mut rng = mt::Mt19937::seed(seed);
    let values: Vec<usize> = (0..count).map(|_| rng.randrange(modulo)).collect();
    println!("{}", serde_json::to_string(&values).unwrap());
    0
}

fn cmd_bench(_args: &[String]) -> i32 {
    let values: Vec<f64> = (0..50).map(|i| if i % 3 == 0 { 0.0 } else { 1.0 }).collect();
    let a: Vec<f64> = (0..50).map(|i| (i % 4 != 0) as u8 as f64).collect();
    let b: Vec<f64> = (0..50).map(|i| (i % 5 != 0) as u8 as f64).collect();

    let iterations = 10_000;
    let repeats = 20;

    let start = Instant::now();
    let mut sink = 0.0;
    for r in 0..repeats {
        let (lo, hi) = stats::bootstrap_ci(&values, 0.95, iterations, r as i64);
        sink += lo + hi;
    }
    let bootstrap_ms = start.elapsed().as_secs_f64() * 1000.0;

    let start = Instant::now();
    for r in 0..repeats {
        let (lo, hi) = stats::paired_bootstrap_ci(&a, &b, 0.95, iterations, r as i64);
        sink += lo + hi;
    }
    let paired_ms = start.elapsed().as_secs_f64() * 1000.0;

    let start = Instant::now();
    for _ in 0..repeats {
        for c in 0..=10usize {
            sink += stats::pass_at_k(10, c, 5).unwrap();
        }
    }
    let passk_ms = start.elapsed().as_secs_f64() * 1000.0;

    let reference = (0..400).map(|i| format!("word{} token{}", i % 97, i)).collect::<Vec<_>>().join(" ");
    let items: Vec<(String, String)> = (0..200)
        .map(|i| (format!("item{i}"), reference.chars().skip(i * 3).take(400).collect()))
        .collect();
    let start = Instant::now();
    for _ in 0..repeats {
        let result = contam::scan(&items, &reference, 13, 0.5).unwrap();
        sink += result.contamination_rate as f64;
    }
    let contamination_ms = start.elapsed().as_secs_f64() * 1000.0;

    println!("{{\"sink\":{sink:.6},\"bootstrap_ms\":{bootstrap_ms:.3},\"paired_bootstrap_ms\":{paired_ms:.3},\"pass_at_k_ms\":{passk_ms:.3},\"contamination_ms\":{contamination_ms:.3},\"ops\":{repeats}}}");
    0
}

fn cmd_selftest(_args: &[String]) -> i32 {
    let mut failures = 0;
    let check = |name: &str, got: f64, want: f64, tol: f64, failures: &mut i32| {
        if (got - want).abs() > tol {
            eprintln!("FAIL {name}: got {got}, want {want}");
            *failures += 1;
        } else {
            println!("ok   {name} = {got}");
        }
    };
    check("pass_at_k(10,2,5)", stats::pass_at_k(10, 2, 5).unwrap(), 7.0 / 9.0, 1e-15, &mut failures);
    check("pass_at_k(10,0,10)", stats::pass_at_k(10, 0, 10).unwrap(), 0.0, 0.0, &mut failures);
    check("pass_at_k(10,9,5)", stats::pass_at_k(10, 9, 5).unwrap(), 1.0, 0.0, &mut failures);
    check("inv_cdf(0.975)", norm::inv_cdf(0.975), 1.959963984540054, 1e-12, &mut failures);
    check("inv_cdf(0.8)", norm::inv_cdf(0.8), 0.8416212335729143, 1e-12, &mut failures);
    check("mde(30)", stats::minimum_detectable_effect(30, 0.5, 0.05, 0.8).unwrap(),
          (1.959963984540054 + 0.8416212335729143) * (0.5f64 / 30.0).sqrt(), 1e-12, &mut failures);
    check("mcnemar-free holm", stats::holm_bonferroni(&[0.01, 0.04, 0.03, 0.2]).unwrap()[1], 0.09, 1e-15, &mut failures);
    let ece = calib::expected_calibration_error(&[0.9, 0.9, 0.6, 0.6], &[1.0, 1.0, 0.0, 0.0], 10).unwrap();
    check("ece", ece, 0.35, 1e-15, &mut failures);
    let brier = calib::brier_score(&[0.9, 0.9, 0.6, 0.6], &[1.0, 1.0, 0.0, 0.0]).unwrap();
    check("brier", brier, 0.185, 1e-15, &mut failures);
    if failures == 0 {
        println!("all self-checks passed");
        0
    } else {
        eprintln!("{failures} self-check(s) failed");
        1
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = match args.first().map(|s| s.as_str()) {
        Some("run") => cmd_run(&args[1..]),
        Some("mt") => cmd_mt(&args[1..]),
        Some("bench") => cmd_bench(&args[1..]),
        Some("selftest") => cmd_selftest(&args[1..]),
        Some("--version") | Some("-V") => {
            println!("equaliser-core {}", env!("CARGO_PKG_VERSION"));
            0
        }
        _ => {
            eprintln!("equaliser-core {}\n  run <jobs.json> [out.json]\n  mt <seed> <count> <mod>\n  bench\n  selftest", env!("CARGO_PKG_VERSION"));
            2
        }
    };
    std::process::exit(code);
}
