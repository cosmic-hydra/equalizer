//! Batch protocol: one JSON array of jobs in, one JSON array of results out.
//!
//! A batch rather than one process per computation is deliberate. Spawning a
//! process costs milliseconds; a bootstrap costs microseconds to milliseconds.
//! Per-call spawning would make the "fast" path slower than the Python it
//! replaces, which is the classic way a native rewrite loses to the interpreter.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::calib;
use crate::contam;
use crate::stats;

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum Job {
    Bootstrap {
        values: Vec<f64>,
        #[serde(default = "default_iterations")]
        iterations: usize,
        #[serde(default = "default_level")]
        level: f64,
        #[serde(default)]
        seed: i64,
    },
    PairedBootstrap {
        a: Vec<f64>,
        b: Vec<f64>,
        #[serde(default = "default_iterations")]
        iterations: usize,
        #[serde(default = "default_level")]
        level: f64,
        #[serde(default)]
        seed: i64,
    },
    PassAtK {
        cases: Vec<(usize, usize, usize)>,
    },
    Holm {
        pvalues: Vec<f64>,
    },
    Mde {
        n: usize,
        #[serde(default = "default_baseline")]
        baseline: f64,
        #[serde(default = "default_alpha")]
        alpha: f64,
        #[serde(default = "default_power")]
        power: f64,
    },
    RequiredN {
        delta: f64,
        #[serde(default = "default_baseline")]
        baseline: f64,
        #[serde(default = "default_alpha")]
        alpha: f64,
        #[serde(default = "default_power")]
        power: f64,
    },
    Wilson {
        successes: usize,
        n: usize,
    },
    Calibration {
        confidences: Vec<f64>,
        outcomes: Vec<f64>,
        #[serde(default = "default_bins")]
        bins: usize,
    },
    Contamination {
        items: Vec<(String, String)>,
        reference: String,
        n: usize,
        #[serde(default = "default_threshold")]
        threshold: f64,
    },
}

fn default_iterations() -> usize {
    10_000
}
fn default_level() -> f64 {
    0.95
}
fn default_baseline() -> f64 {
    0.5
}
fn default_alpha() -> f64 {
    0.05
}
fn default_power() -> f64 {
    0.8
}
fn default_bins() -> usize {
    10
}
fn default_threshold() -> f64 {
    0.5
}

#[derive(Debug, Serialize)]
pub struct Outcome {
    pub ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

fn ok(value: Value) -> Outcome {
    Outcome {
        ok: true,
        value: Some(value),
        error: None,
    }
}

fn err(message: String) -> Outcome {
    Outcome {
        ok: false,
        value: None,
        error: Some(message),
    }
}

pub fn run_job(job: &Job) -> Outcome {
    match job {
        Job::Bootstrap {
            values,
            iterations,
            level,
            seed,
        } => {
            if values.is_empty() {
                return err("bootstrap of empty sequence".into());
            }
            let (lo, hi) = stats::bootstrap_ci(values, *level, *iterations, *seed);
            ok(json!([lo, hi]))
        }
        Job::PairedBootstrap {
            a,
            b,
            iterations,
            level,
            seed,
        } => {
            if a.len() != b.len() {
                return err("paired inputs must have equal length".into());
            }
            if a.is_empty() {
                return err("paired bootstrap of empty sequence".into());
            }
            let (lo, hi) = stats::paired_bootstrap_ci(a, b, *level, *iterations, *seed);
            ok(json!([lo, hi]))
        }
        Job::PassAtK { cases } => {
            let mut out = Vec::with_capacity(cases.len());
            for (n, c, k) in cases {
                match stats::pass_at_k(*n, *c, *k) {
                    Ok(v) => out.push(json!(v)),
                    Err(e) => return err(e),
                }
            }
            ok(json!(out))
        }
        Job::Holm { pvalues } => match stats::holm_bonferroni(pvalues) {
            Ok(v) => ok(json!(v)),
            Err(e) => err(e),
        },
        Job::Mde {
            n,
            baseline,
            alpha,
            power,
        } => match stats::minimum_detectable_effect(*n, *baseline, *alpha, *power) {
            Ok(v) => ok(json!(v)),
            Err(e) => err(e),
        },
        Job::RequiredN {
            delta,
            baseline,
            alpha,
            power,
        } => match stats::required_n(*delta, *baseline, *alpha, *power) {
            Ok(v) => ok(json!(v)),
            Err(e) => err(e),
        },
        Job::Wilson { successes, n } => match stats::wilson_interval(*successes, *n) {
            Ok((lo, hi)) => ok(json!([lo, hi])),
            Err(e) => err(e),
        },
        Job::Calibration {
            confidences,
            outcomes,
            bins,
        } => match calib::expected_calibration_error(confidences, outcomes, *bins) {
            Ok(ece) => match (
                calib::maximum_calibration_error(confidences, outcomes, *bins),
                calib::brier_score(confidences, outcomes),
                calib::reliability_table(confidences, outcomes, *bins),
            ) {
                (Ok(mce), Ok(brier), Ok(rows)) => {
                    let table: Vec<Value> = rows
                        .iter()
                        .map(|r| {
                            json!({
                                "bin_low": r.bin_low,
                                "bin_high": r.bin_high,
                                "n": r.n,
                                "confidence": r.confidence,
                                "accuracy": r.accuracy,
                                "gap": r.gap,
                            })
                        })
                        .collect();
                    ok(json!({"ece": ece, "mce": mce, "brier": brier, "reliability": table}))
                }
                _ => err("calibration failed".into()),
            },
            Err(e) => err(e),
        },
        Job::Contamination {
            items,
            reference,
            n,
            threshold,
        } => match contam::scan(items, reference, *n, *threshold) {
            Ok(result) => {
                let rows: Vec<Value> = result
                    .rows
                    .iter()
                    .map(|r| {
                        json!({
                            "example_id": r.example_id,
                            "n_grams": r.n_grams,
                            "overlap": r.overlap,
                            "status": r.status,
                        })
                    })
                    .collect();
                ok(json!({
                    "rows": rows,
                    "flagged": result.flagged,
                    "undecidable": result.undecidable,
                    "decidable": result.decidable,
                    "contamination_rate": result.contamination_rate,
                    "reference_ngrams": result.reference_ngrams,
                }))
            }
            Err(e) => err(e),
        },
    }
}
