//! Calibration metrics (Guo et al. 2017), transcribed from `calibration.py`.

pub struct Reliability {
    pub bin_low: f64,
    pub bin_high: f64,
    pub n: usize,
    pub confidence: f64,
    pub accuracy: f64,
    pub gap: f64,
}

fn validate(confidences: &[f64], outcomes: &[f64]) -> Result<(), String> {
    if confidences.len() != outcomes.len() {
        return Err("confidences and outcomes must have equal length".into());
    }
    if confidences.is_empty() {
        return Err("calibration of empty sequence".into());
    }
    for c in confidences {
        if !(0.0..=1.0).contains(c) {
            return Err(format!("confidence out of [0, 1]: {c}"));
        }
    }
    for y in outcomes {
        if *y != 0.0 && *y != 1.0 {
            return Err(format!("outcome must be 0 or 1: {y}"));
        }
    }
    Ok(())
}

pub fn reliability_table(confidences: &[f64], outcomes: &[f64], bins: usize) -> Result<Vec<Reliability>, String> {
    validate(confidences, outcomes)?;
    if bins < 1 {
        return Err("bins must be positive".into());
    }
    let mut buckets: Vec<Vec<(f64, f64)>> = vec![Vec::new(); bins];
    for (c, y) in confidences.iter().zip(outcomes.iter()) {
        let mut index = (*c * bins as f64) as usize;
        if index >= bins {
            index = bins - 1;
        }
        buckets[index].push((*c, *y));
    }
    let mut rows = Vec::new();
    for (index, pairs) in buckets.iter().enumerate() {
        if pairs.is_empty() {
            continue;
        }
        let n = pairs.len();
        let mut conf_sum = 0.0;
        let mut acc_sum = 0.0;
        for (c, y) in pairs {
            conf_sum += *c;
            acc_sum += *y;
        }
        let confidence = conf_sum / n as f64;
        let accuracy = acc_sum / n as f64;
        rows.push(Reliability {
            bin_low: index as f64 / bins as f64,
            bin_high: (index + 1) as f64 / bins as f64,
            n,
            confidence,
            accuracy,
            gap: accuracy - confidence,
        });
    }
    Ok(rows)
}

pub fn expected_calibration_error(confidences: &[f64], outcomes: &[f64], bins: usize) -> Result<f64, String> {
    let rows = reliability_table(confidences, outcomes, bins)?;
    let mut total = 0.0;
    for row in &rows {
        total += row.gap.abs() * row.n as f64;
    }
    Ok(total / confidences.len() as f64)
}

pub fn maximum_calibration_error(confidences: &[f64], outcomes: &[f64], bins: usize) -> Result<f64, String> {
    let rows = reliability_table(confidences, outcomes, bins)?;
    let mut m = 0.0f64;
    for row in &rows {
        m = m.max(row.gap.abs());
    }
    Ok(m)
}

pub fn brier_score(confidences: &[f64], outcomes: &[f64]) -> Result<f64, String> {
    validate(confidences, outcomes)?;
    let mut total = 0.0;
    for (c, y) in confidences.iter().zip(outcomes.iter()) {
        total += (*c - *y) * (*c - *y);
    }
    Ok(total / confidences.len() as f64)
}
