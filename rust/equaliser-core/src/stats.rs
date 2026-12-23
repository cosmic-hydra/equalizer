//! Statistics kernels, transcribed from `equaliser/stats.py`.
//!
//! Every operation is written in the same order as the Python it replaces —
//! same summation order, same loop bounds, same clamp points — because that is
//! what makes a parity test able to assert equality rather than tolerance.

use crate::mt::Mt19937;
use crate::norm;

pub fn mean(values: &[f64]) -> f64 {
    let mut total = 0.0;
    for v in values {
        total += *v;
    }
    total / values.len() as f64
}

pub fn stdev(values: &[f64]) -> f64 {
    let n = values.len();
    if n < 2 {
        return 0.0;
    }
    let m = mean(values);
    let mut total = 0.0;
    for v in values {
        total += (*v - m) * (*v - m);
    }
    (total / (n as f64 - 1.0)).sqrt()
}

/// Linear-interpolated quantile on a sorted slice (R type 7).
pub fn quantile(sorted: &[f64], q: f64) -> f64 {
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q * (sorted.len() as f64 - 1.0);
    let lo = pos.floor();
    let hi = pos.ceil();
    if lo == hi {
        return sorted[lo as usize];
    }
    sorted[lo as usize] + (sorted[hi as usize] - sorted[lo as usize]) * (pos - lo)
}

fn sort_in_place(values: &mut [f64]) {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
}

pub fn bootstrap_ci(values: &[f64], level: f64, iterations: usize, seed: i64) -> (f64, f64) {
    let n = values.len();
    let mut rng = Mt19937::seed(seed);
    let mut stats: Vec<f64> = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let mut total = 0.0;
        for _ in 0..n {
            total += values[rng.randrange(n)];
        }
        stats.push(total / n as f64);
    }
    sort_in_place(&mut stats);
    let alpha = (1.0 - level) / 2.0;
    (quantile(&stats, alpha), quantile(&stats, 1.0 - alpha))
}

pub fn paired_bootstrap_ci(a: &[f64], b: &[f64], level: f64, iterations: usize, seed: i64) -> (f64, f64) {
    let n = a.len();
    let mut rng = Mt19937::seed(seed);
    let mut deltas: Vec<f64> = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let mut total = 0.0;
        for _ in 0..n {
            let i = rng.randrange(n);
            total += a[i] - b[i];
        }
        deltas.push(total / n as f64);
    }
    sort_in_place(&mut deltas);
    let alpha = (1.0 - level) / 2.0;
    (quantile(&deltas, alpha), quantile(&deltas, 1.0 - alpha))
}

/// Unbiased pass@k, product form (Chen et al. 2021, Eq. 1).
pub fn pass_at_k(n: usize, c: usize, k: usize) -> Result<f64, String> {
    if n == 0 {
        return Err("n must be positive".into());
    }
    if c > n {
        return Err("c must be <= n".into());
    }
    if k == 0 || k > n {
        return Err("k must be in 1..=n".into());
    }
    if n - c < k {
        return Ok(1.0);
    }
    let mut prod = 1.0f64;
    for i in (n - c + 1)..=n {
        prod *= 1.0 - k as f64 / i as f64;
    }
    Ok(1.0 - prod)
}

/// Holm-Bonferroni adjusted p-values, order preserved.
pub fn holm_bonferroni(pvalues: &[f64]) -> Result<Vec<f64>, String> {
    let m = pvalues.len();
    if m == 0 {
        return Ok(Vec::new());
    }
    for p in pvalues {
        if !(0.0..=1.0).contains(p) {
            return Err("p-values must be in [0, 1]".into());
        }
    }
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|x, y| {
        pvalues[*x]
            .partial_cmp(&pvalues[*y])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut adjusted = vec![0.0f64; m];
    let mut running = 0.0f64;
    for (rank, idx) in order.iter().enumerate() {
        let scaled = (1.0f64.min((m - rank) as f64 * pvalues[*idx])).max(0.0);
        running = running.max(scaled);
        adjusted[*idx] = running;
    }
    Ok(adjusted)
}

pub fn minimum_detectable_effect(n: usize, baseline: f64, alpha: f64, power: f64) -> Result<f64, String> {
    if n == 0 {
        return Err("n must be positive".into());
    }
    if !(0.0 < baseline && baseline < 1.0) {
        return Err("baseline must be in (0, 1)".into());
    }
    if !(0.0 < alpha && alpha < 0.5) || !(0.0 < power && power < 1.0) {
        return Err("alpha must be in (0, 0.5) and power in (0, 1)".into());
    }
    let variance = 2.0 * baseline * (1.0 - baseline);
    Ok((norm::inv_cdf(1.0 - alpha / 2.0) + norm::inv_cdf(power)) * (variance / n as f64).sqrt())
}

pub fn required_n(delta: f64, baseline: f64, alpha: f64, power: f64) -> Result<usize, String> {
    if delta <= 0.0 {
        return Err("delta must be positive".into());
    }
    let variance = 2.0 * baseline * (1.0 - baseline);
    let z = norm::inv_cdf(1.0 - alpha / 2.0) + norm::inv_cdf(power);
    Ok((variance * (z / delta).powi(2)).ceil() as usize)
}

pub fn wilson_interval(successes: usize, n: usize) -> Result<(f64, f64), String> {
    if n == 0 {
        return Err("n must be positive".into());
    }
    if successes > n {
        return Err("successes must be in [0, n]".into());
    }
    let z = 1.959_963_984_540_054f64;
    let p = successes as f64 / n as f64;
    let denom = 1.0 + z * z / n as f64;
    let centre = (p + z * z / (2.0 * n as f64)) / denom;
    let half = (z * (p * (1.0 - p) / n as f64 + z * z / (4.0 * (n as f64).powi(2))).sqrt()) / denom;
    if successes == 0 {
        return Ok((0.0, (centre + half).min(1.0)));
    }
    if successes == n {
        return Ok(((centre - half).max(0.0), 1.0));
    }
    Ok(((centre - half).max(0.0), (centre + half).min(1.0)))
}
